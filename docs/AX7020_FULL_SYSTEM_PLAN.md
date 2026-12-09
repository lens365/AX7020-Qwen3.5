# ALINX AX7020 (Zynq-7020) Qwen3.5-0.8B 软硬件系统加速规划

> **文档定位**: 基于 2026-12-09 实板联调实测数据（`pfover` → `pfphase3`/`pfdecode` → `hybrid125` → **`pfsys_next` / `AX7020-system-pingpong`**）、本机布线报告（`rphase3`、`rdgfixed`、`rdecnext`、`rprefnext`）、权重清单（`qwen35_weights_64k_manifest.json`），以及 **AMD/Xilinx 官方文档（`UG585` / `UG1145` / `DS187` / `UG479` / `WP486`）**、**Apache TVM VTA**、**UCB Gemmini**、**NVIDIA CUTLASS & CUDA 13.4**、**Google TPU**、**DeepSeek（`DeepInfer` / `DeepGEMM` / `FlashMLA`）**、**MiniMax（`MFlashKV` / `Lightning Attention`）**、**`llama.cpp`**、**KUDA** 与 **`u-dma-buf`** 的架构对比，整理端到端优化方案与当前实测进度。
> **当前状态（2026-12-09）**。默认入口使用 16-token C/NEON GDN 分块、批量 C Attention、Q8 输出头和 `resident` 乒乓。125 MHz 的自动模式在本轮新增 17–24 token 时选 `prefill8_paired125.bit`，其他 Prefill 选 `prefill_fifo125.bit`，稳态生成用 `decode125.bit`。实板复跑的 22/64 token TTFT 为 **2.748 / 6.410 s**，18 token 续聊 TTFT 为 **2.301 s**，64 token 之后的稳态 Decode 为 **460.9 ms/token**。 [整机实测](../pfsys_next/logs/system_kv_prefill_board.log)

同硬件、同提示的 [原路径](../pfsys_next/logs/system_prefill_gdn0.log) 与 [分块路径](../pfsys_next/logs/system_prefill_gdn16.log) 中，64 token TTFT 从 6.983 s 降到 6.510 s，GDN 内核累计时间从 1.819 s 降到 1.369 s。两路 HP 仍合计读取 504,987,648 B。两组提示和续聊的生成 ID 一致，KV 前缀检查通过。GDN 单层 64 token 从 99.5 ms 降至 76.6 ms，分段续算对照检查覆盖最终状态与逐 token 输出。设置 `QWEN_GDN_BLOCK=0` 可选回原递推。 [内核实板记录](../pfsys_next/logs/prefill_gdn_paired_board.log)

短提示镜像 `prefill8_paired125.bit` 用 8 路 token × 16 个权重每拍，交错相邻两行的 FP32 缩放，保留每行原有的块累加顺序。布局后占用 138/140 BRAM36、206/220 DSP，125 MHz 计算时钟和 166.67 MHz HP 时钟通过布线时序检查，WNS +0.244 ns、WHS +0.036 ns。22 token 投影从 1.026 s 降至 0.833 s，64 token 从 2.035 s 上升至 2.115 s。 [逐值联仿](../pfsys_next/prefill_fifo/logs/prefill8_paired_compact_cosim_postcheck.log) · [实板记录](../pfsys_next/logs/system_prefill8_paired_board.log)

### KV Cache 与 PL 前向调度

- 6 层 Full Attention 的 V Cache 改成每次累加 16 个 token 的块，保留 FP32 和每个输出的累加顺序。4096 token 下，六层 Attention 微基准从约 421 ms 降到 210 ms。512、2048、2049 和 4096 token 的结果和原板载库逐位一致。 [内核实测](../pfsys_next/logs/kv_native_board.log)
- PL 输出的整批 Q/K/V 交给 C 做归一化、RoPE、写页和因果注意力。最后一层可在 PL 算末尾 Q 的同时，只写入此前的新 K/V。NumPy 回退直接在页内做 GQA，临时空间由拼接和重复完整 K/V 改为 logits 与一页输出。
- 64-token 实板对话中，Attention CPU 从 522.3 ms 降到 368.8 ms，TTFT 从 6.547 s 降到 6.410 s。两组提示和续聊的生成 ID 一致，已有 KV 前缀逐值通过。指定 `--max` 时，预留空间按回复上限收缩，能装下本轮和回复的缓存会继续复用。 [对话实测](../pfsys_next/logs/system_kv_prefill_board.log)
- 用合成的已有 KV 验证整条 PL 前向，2047→2050 token 的三 token Prefill 通过 7 次原生 Attention 批调用，4095→4096 的 Decode 通过 6 次原生调用。两条路径都核对了已有页内容，4096 边界的单步耗时为 664.5 ms。 [长上下文实板边界](../pfsys_next/logs/system_kv_long_board.log)

---

## 1. 硬件边界与实测基线

### 1.1 硬件平台实测上限（ALINX AX7020 / `XC7Z020-2CLG400I`，已由实板 SLCR + 整板报告 + AMD 官方文档核准）
| 硬件子系统 | 物理规格与实板/官方核准上限 | 关键约束（决定方案取舍） |
|---|---|---|
| **PS 处理器与实测时钟** | 实板 `SLCR` 读出：`ARM_PLL=1533.33 MHz → CPU 766.67 MHz`（覆盖 `ps7_params.tcl` 的 666.67）；`FCLK0` 由各自工程决定（`rphase3` `112.511 MHz` / `rdgfixed` `100.000 MHz`），`FCLK1=166.667 MHz` | 双核 NEON 预取读实测上限 **1,259 MB/s**；实板 `LM Head (OMP=2)` 热态 `topk` **`183.4–184.5 ms`**（冷态第一次可到 **`5.98 s`**，见 `pfdecode_board_profile.log:47`）、`argmax` **`117.18 ms`** |
| **外部内存与非缓存访问** | 1 GB 32-bit DDR3（`DDR_PLL=1066.67 → DDR_3x=533.33 MHz / DDR_2x=355.56 MHz`），理论峰 **4.27 GB/s**，boot `mem=512M` | 实板 `0x20000000` `/dev/mem O_SYNC` 实测：`.T` 跨步读 **36.67 MB/s**、顺序读 **73.45 MB/s**（`pfphase3` `64-tok` 回拷实测 **`67.5 MB/s`**）、顺序写 **91.96 MB/s**；可缓存区拷贝 **299.75 MB/s**；150 个 BFP8 投影权重共 **`497,025,024` 参数 / `504,791,040 B`（`1.015625 B/weight`**，每 64 权重配 `1 B uint8` 指数） |
| **PS-PL 端口与 DDRC 拓扑** | **`UG585` / `UG1145`**：DDRC 共 4 个内部 AXI 端口，PL 的 4 个 HP 两两复用——**`HP0+HP1` 共用 Port 3，`HP2+HP3` 共用 Port 2**；双端口 (`HP0+HP2 @ 166.67 MHz × 64b`) 理论线速 **2.67 GB/s**；`S_AXI_ACP` 需同时核对 **`ARUSER[0]/ARCACHE[1]` 与 `AWUSER[0]/AWCACHE[1]`** + 可缓存 CPU 映射与同步所有权 | 1) `pfover` 计数器 `read_compute_cycles` 在 `read0 \|\| read2` 时即累加而字节计全周期，不能推算出“双口并发 2.276 GB/s”（该微基准按全周期仅 **~0.107 GB/s**）；<br>2) 按全投影耗时实测的带宽来自独立 `pfdecode`：**`497.0 MB / 252.2 ms = 1.97 GB/s`**（对比 2.67 GB/s 线速），已确认 `HP0+HP2` 用满 PL 全部 2 个独立 DDRC 端口；再加 `HP1/HP3` 只会同端口争抢 |
| **PL 逻辑与 DSP 资源上限** | 53,200 LUT / 106,400 FF / 140 BRAM36 (280 BRAM18) / 220 **`25×18` DSP48E1**；注意 `DS187` 的 **`FAXI_MAX = 250 MHz` 仅指 PS-PL AXI 接口规格**，计算核频率由布局布线后 WNS 决定 | 1) **DSP48E1 (`25×18`) 不能直接套 `WP486` (`27×18` DSP48E2) 双 MAC**：16 位间隔虽能拆出单次乘积，但两最大正乘积和 `32768` 已超出低位有符号 16 位范围，无法直接持续累加；`W8A16` 与现阶段约束下只按 **1 MAC/DSP** 预算；<br>2) **BRAM 容量下限**：`3584×16b = 7 KiB` 容量下限是 **4 个 BRAM18**（`dgfixed` 分银行实际用了 **8 个 BRAM18**）；整片 BRAM 合计约 `630 KiB`，`Tile-K` 若不同时对输出行分块，保留全部 `6144×64` FP32 部分和需要 **1.5 MiB**，超出整片 BRAM 容量 |

### 1.2 实板全版本进度对照（全部来自真机日志）
来源：`pfover_chat_live.log`、`../pfphase3/logs/{pfphase3_board_profile.log, pfdecode_board_profile.log}`（`ctx=256`，Sampling `T=0.7/top_k=40/top_p=0.9`）：

| 路径 / 版本 | 运行配置与时钟 | Prefill 总耗时 (22 / 64 tok) | 其中 PL 投影 | Prefill 非 PL / 复制 | 首可见 Token (TTFT) | Decode 生成速度 |
|---|---|---:|---:|---:|---:|---:|
| **纯 ARM 基线** | CPU 766.67 MHz | 11.15 s (22 tok含首字) / 32.94 s (64 tok) | 0 | 全部 | 11.15 s / 32.94 s | **~0.918 s/tok** (`bfp8_gemv` ~0.58 s) |
| **`pfover` (27-tok 实板)** | 100 / 166.67 MHz | 7,621.5 ms | 2,289.6 ms | ~5,331.9 ms | 13,816.8 ms | ~2.91 s/step (`T=1` 进 PL 占 1.25 s) |
| **`pfphase3` (`rphase3` 实板)** | **112.5 MHz** 计算 / 166.7 MHz HP +PL `[T,M]` | **4,208.0 ms** (22t) / **12,063.1 ms** (64t) | **1,374.5 ms** (22t) / **3,286.3 ms** (64t) | `copy=505/1464 ms`, `gdn=1214/3589 ms`, `pack=208/575 ms` | **4,393.2 ms** (22t) / **12,254.6 ms** (64t) | **~1.20 s/step** (`gen 2步=2400.6 ms`, PL 占 707.1 ms) |
| **`pfdecode` (`rdgfixed` 实板)** | **100 MHz** 计算 / 166.7 MHz HP（专用 `T=1` 核） | 29,152.4 ms (22t 逐 token 调 PL) | 8.8 ms (第 0 步外加逐字) | `linear_cpu=1224.7 ms` | 35,138.6 ms (含首次冷态 `topk=5984 ms`) | **717.1 ms/tok (`1.395 tok/s`)**<br>(PL 投影 **`252.2 ms` = `1.97 GB/s`**) |
| **`hybrid125` (`pfsys` 实板)** | **125 MHz** 同会话切 `prefill125` ↔ `decode125` + C Attn | **3,068.2 ms** (22t) / **8,058.6 ms** (64t) | **1,201.6 ms** (22t) / **2,822.9 ms** (64t) | `64t copy=863.5 ms`, `linear_cpu=2665.4 ms`, `pack=396.5 ms` | **3,185.6 ms** (22t) / **8,182.3 ms** (64t) | **548.7–548.8 ms/tok (`1.822 tok/s`)**<br>(稳态后续 `532.0–533.5 ms`, `LM topk ~115.6 ms`) |
| **`pfsys_next` (`system_prefill_resident`)** | **125 MHz** `prefill_fifo125` ↔ `decode125` + `Q8 Head` + `resident` 乒乓 | **2,825.9 ms** (22t) / **6,846.0 ms** (64t) | **1,109.7 ms** (22t) / **2,030.5 ms** (64t) | `64t copy=496.2 ms`, 后台叠入 `74.2M` 拍 GDN/打包，单扫 `505 MB` | **2,883.8 ms** (22t) / **6,909.9 ms** (64t)<br>(18t 续聊 `2,592.9 ms`) | **496.2–500.0 ms/tok (`2.000–2.015 tok/s`)**<br>(稳态后续 **`482.0 ms`**, `Q8 topk ~56 ms`, PL `238.2 ms`) |
| **`rdecnext` (`system_decode`, 已否决)** | **125 MHz** `decode_group125` (合批 `launches=108`) | `3,117.6 ms` (22t) / `7,454.6 ms` (64t) | 沿用旧 prefill 核 | — | `3,176.6 / 7,518.8 ms` | **578.2–584.1 ms/tok (`1.712–1.729 tok/s`) [已否决]**<br>(PL 涨至 `34.12M` 拍 / `283.1 ms`, 慢于 `decode125`) |

> **关键分析结论**：`pfdecode_board_profile.log:49` 中 `717.1 ms/tok` 的构成里，PL 投影占 **`252.2 ms`（`1.97 GB/s`）**，其余约 **`465 ms/tok`** 来自投影外部（`LM Head topk 184.5–220.6 ms` + `linear_cpu ~70 ms` + `result_copy ~39 ms` + `pack ~29 ms` + 其余 Attention/MLP/Python 开销 `~120 ms`）。按 497 MB 权重算，即使把投影读速推到双 HP 理论线速 `2.67 GB/s`（估算省约 `66 ms`），其他开销不变也仅降到 `~651 ms/tok`（`1.54 tok/s`）。因此必须同时优化 `LM Head` 与外围 CPU 开销，才能推动端到端 Decode 跨过 `1.70 tok/s` 并继续提升。

### 1.3 从 `pfphase3` 与 `pfdecode` 实板账单定位的四项瓶颈
1. **Prefill (`pfphase3` 22t=4.21s / 64t=12.06s) 的三大主要开销**：
   - **PS 端 `linear_cpu_ms`（22t `1,213.6 ms` / 64t `3,589.4 ms`）与 `result_copy_ms`（22t `505.3 ms` / 64t `1,464.4 ms`）**：合计占 Prefill 总耗时的 **41%~42%**（其中 `98.88 MB / 1,464.4 ms = 67.5 MB/s`，受限于 `/dev/mem O_SYNC` 非缓存读取以及 C 层循环下沉不足）；
   - **PL 投影本身（22t `1,374.5 ms` / 64t `3,286.3 ms`, ~0.15 GB/s）**：虽然 `rphase3` 已过 `112.5 MHz` 时序且输出了 `[T, M]`（`store_rows` 用 16-row BRAM tile 重排），但 `process_rows` 内部仍是逐行串行消费权重与 `scale_rows` (`II=8`, `48 DSP`, `19.3K LUT`)，计算周期高达 `145.6M` / `339.3M` 拍（仅 `22M` 拍和读数据重叠）；
   - **冷态 `LM Head` 偶发约 6 秒缺页延迟**：在 `pfdecode` 日志第 47 行出现首次 `[LM head] topk_ms=5984.4`（后续热态恢复至 `183.4–220.6 ms`），需要锁定 128 MB Embedding 页缓存防止换出。
2. **Decode (`pfdecode` `717.1 ms/tok`) 的主要耗时集中在投影之外（`252 ms` vs 非投影 `465 ms`）**：
   - `LM Head` 单次 `topk` 占 **`185–221 ms`**（26%~31%）；
   - `linear_cpu` (`70 ms`) + `result_copy` (`39 ms`) + `pack` (`29 ms`) + Attention/MLP/Python 胶水占 **`~245–280 ms`**。
3. **缩放器 `scale_rows` 与部分和预算边界**：
   - 旧 `pfover` 的 `scale_blocks` 占 `70 DSP`，`pfphase3` 的 `scale_rows` HLS 报告已降至 **`48 DSP`**（`scale_rows_csynth.rpt:64`）；若改 2-lane 复用，能否维持 `II=1` 取决于 `FP32` 累加反馈延迟和存储端口约束，需由综合报告验证；
   - `xq[16][3584]` 占用较多 BRAM，若做 `Tile-K` 切分激活，**必须连输出行分块 `M_tile` 一起计算部分和 BRAM 总量**（例如 6144 行 × 64 token 的全量 FP32 部分和需 `1.5 MiB`，超过 Z7020 全片 ~630 KiB BRAM 总量）。
4. **静态单模式启动与同会话切换成本**：
   - 早期驱动（`qwen_pl.py:28-36`）由设备树 `compatible` 决定 `pfphase3` 或 `pfdecode`；要做 `Prefill <-> Decode` 同会话 `/dev/xdevcfg` 切换，**4 MB 位流按 PCAP ~145 MB/s 仅传输就需 ~28 ms**，还需加上 DMA 停稳、时钟复位与镜像重认，应以下一个 token 正确产出为实测终点。

---

## 2. 一手开源项目与架构文档对标映射（含 2026-12-09 12:50 落地状态）

| 参考来源（已核对源码/文档） | 核心设计机制与实测规律 | 映射到 AX7020 的具体方案 | 当前状态（12:50） |
|---|---|---|---|
| **Google TPU**<br>(`scaling-book/{tpus,roofline,inference}`) | 权重受限 Roofline 临界批大小 $B_{\text{crit}} = \frac{C_{\text{MAC}}}{W_{\text{ddr}}} \cdot \text{bytes per weight}$；MXU 权重在上一块计算阴影预装入；VPU 在 VMEM 上直接做归约与激活融合不回写 HBM。 | 按 manifest 实算 BFP8 = **$1.015625\text{ B/weight}$**；以双口理论线速 $2.67\text{ GB/s}$ 与 `112.5 MHz × 128 MAC` (`14.4 GMAC/s`) 计，算力/带宽拐点在 $B_{\text{crit}} \approx 5.5\text{ tok}$（以 `pfdecode` 实测 `1.97 GB/s` 计约 $7.4\text{ tok}$）。因 `DSP48E1` (`25×18`) 无法套 `WP486` 双 MAC，**`W8A16` 算力上限为 `1 MAC/DSP`**。故 **Prefill ($T \ge 22$)** 重点减少气泡、提频与削减非 PL 拷贝；**Decode ($T=1$)** 除利用 `HP0+HP2` 外，需同步降低 **`LM Head` (`185–221 ms`) 与外围 CPU (`~245 ms`)** 耗时。 | **部分上线 + 待上板**<br>已稳过 125 MHz；`Q8 Head` 降低约一半扫表耗时；`decode_ffn_buffered` 已过联仿待测板；Prefill `Tile-K` 融合未做 |
| **Apache TVM VTA (`xc7z020`)**<br>(`vta.cc`, `pynq_sample.json`) | 面向 Zynq-7020：`fetch → load / compute / store` 4 级解耦，通过 4 条 1-bit `hls::stream<bool>` RAW/WAR 令牌（`l2g/g2l/g2s/s2g`）无锁并发；SRAM 按 ping-pong 半区复用；`GEMM → ALU` 在 `acc_mem` 上直出 `out_mem`。 | 用依赖信号与双半区静态缓冲替换逐次 CPU 轮询；在 `acc` 出口直接完成缩放与激活后再写回 DDR。 | **主干上线**<br>`prefill_fifo125` 数据流 + `resident` 双槽乒乓已上线；硬件 ALU 片上直通停在 `decode_ffn_buffered` 联仿阶段 |
| **UCB Gemmini**<br>(`Configs.scala`, `AccumulatorScale.scala`) | `Load`/`Execute`/`Store` 解耦 + 地址重叠检查；内层保持 **32-bit 整数累加**，仅在 **Accumulator Drain (`AccumulatorScale`)** 末端做一次浮/定点缩放、LayerNorm/iGELU 与截断。 | 将 `pfphase3` 已降至 **48 DSP** 的 `scale_rows`（`II=8`）评估改为 **2-lane 轮转复用**；能否拿到 `II=1` 取决于 `FP32` 累加反馈与端口冲突。为保逐位一致，仍须保留每 64 元素块独立的权重指数、激活 `xscale` 与累加顺序。 | **未启动**<br>`scale_rows` 2-lane 与更低周期 `decode` 缩放器留待后续评估 |
| **NVIDIA CUTLASS & CUDA 13.4**<br>(`efficient_gemm.md`, `pipeline.md`, `pipelines.html`) | `PipelineAsync` 环队列 (`parity ^= 1`)；Persistent Ping-Pong 交替让两组消费端重叠计算与 Epilogue；**Epilogue 借片上共享缓冲重排**实现连续写回并融合 `SiLU`；`16B LDGSTS` 绕过 L1。 | 在 PL 末端用片上 Epilogue 重排缓冲直接输出 **`[T, M]`** 消除 CPU `.T` 转置，并在条件允许时融合 `gate + up + SiLU`。 | **Prefill 已上线 · Decode 新核已否决**<br>`prefill_fifo125` 双输出 tile 流式 `[T, M]` 已过 140/140 BRAM 并实板降时；`decode_ping` 拆流水实测变慢已退回 |
| **`llama.cpp` CUDA**<br>(`ggml-cuda.cu`, `mmvq.cu`, `mmq.cu`) | 以 `ne11 <= 8` 划分 **`mmvq` (Decode 行并行)** 与 **`mmq` (Prefill 双缓冲分块 GEMM)**；`mmq` 用带 padding 的 `block_q8_1_mmq` 避免 bank 冲突并支持 Epilogue 融合 `GLU`。 | 分轨执行：小 batch ($T \le 4\sim 8$) 走行并行 **`decode_gemv`**，大 batch 走分块 **`prefill_gemm`**。 | **已上线**<br>同会话 `prefill_fifo125.bit` ↔ `decode125.bit` 切换（`73–89 ms`）与 `Q8` 量化输出头已默认启用 |
| **EwokOS KUDA**<br>(`backend.c`, `q4k_gemv3.comp`, `adreno_3d.c`, `adreno_ring.c`, `q8b-speculative-decoding-optimization.md`) | `64 MiB q8b_pool` + `subrange` 零拷贝；`R=8, S=1`（多行共享 `X` 不拆 `K`）+ `fused3` 优于过大 `W`（避免寄存器膨胀）；`adreno_ring` 双 IB 先触发新批再回收旧批；低 IPC 下小算子微融合收益有限，非缓存读取开销大。 | 1) Decode 效仿 `R=4~8, S=1` + 共享 `X`；<br>2) 驱动用双激活/结果槽异步提交；<br>3) 优先削减 `O_SYNC` 回拷、`LM Head` 与 `linear_cpu` 等非投影耗时。 | **双槽/Q8 已上线 · 链式发射未做**<br>双槽异步发射与 PS 融合打包已上线；`decode` 合批新核实测变慢未采用；PL 硬件链式描述符尚未实现 |
| **`ikwzm/udmabuf` (Zynq-7000) & `UG585`** | Zynq 上 PL 走 **`S_AXI_ACP`** 可做硬件缓存一致，但 **`UG585` 要求同时核对读端 `ARUSER[0]/ARCACHE[1]` 与写端 `AWUSER[0]/AWCACHE[1]`**；软件侧 `dma-coherent` 需配合可缓存 CPU 映射及 `sync_for_cpu` 所有权同步。 | 保持 **~505 MB 权重走 `HP0 + HP2`**；低 DDR 输入/输出回拷改用可缓存映射 + `u-dma-buf sync_for_cpu`，或核验 ACP 读写侧 `AxUSER/AxCACHE` 后切换。 | **用户态已实现，受内核限制暂缓**<br>用户态 `u-dma-buf` 同步接口已写完；开发板 `4.9.0-xilinx` 缺设备节点与构建树，暂仍走 `O_SYNC` |
| **DeepSeek Infra**<br>(`DeepInfer` / `DeepGEMM` / `FlashMLA`) | **1. `DeepGEMM` 两级累加 + 打包 `UE8M0`**；**2. `Mega MoE` 持久化核片上融合**；**3. `DeepInfer` 零开销调度 + `FlashMLA` 元数据预计算**（`zos.hpp` 让 CPU 后处理重叠进下一步执行期）。 | 1) 评估 `scale_rows` 2-lane 在 `FP32` 累加反馈下的 `II` 与逐位一致代价；<br>2) 驱动学 `zos.hpp` 让 CPU 拷贝/后处理藏进下一组 PL 执行期；<br>3) 片上 FFN 融合按 `K_tile` 与 `M_tile` 部分和 BRAM 总账核算。 | **`zos` 交叠已上线 · FFN 待上板**<br>`resident` 调度已将 `74.2M` 拍 GDN/打包重叠进 PL 周期；`decode_ffn_buffered` 过联仿待测板 |
| **MiniMax Infra**<br>(`MFlashKV` / `MSA` / `Lightning Attention` / `MiniMax-AI/vllm`) | **1. `MFlashKV` 链式提交与层间前瞻**（`SQEs + fence + doorbell` 降低提交开销）；**2. `Lightning Attention` 分块 & 严格分轨**（Prefill 按 `BLOCK=64` 拆成块内/块间计算，Decode 走独立 `decode_only` 路径）。 | **针对 AX7020 的取舍**。KV 占 6–96 MB，板卡无 NVMe。PL 处理当前投影时 PS 准备独立输入，Decode 使用独立路径，18 层 Prefill GDN 使用 16-token C/NEON 分块。 | **GDN 分块已上线**。Lookup 可用 `QWEN_PROMPT_LOOKUP=1` 启用，硬件链式队列待实现。 |

---

## 3. 分阶段执行计划（Phase 1 → Phase 4）

> **执行约束**：每阶段均以实板 Profiler 毫秒拆分为准，前一阶段未经过实板验证之前，不叠加下一阶段复杂结构。

### Phase 1：基础通路闭环 + 可缓存回拷与 `LM Head` 锁定（主要项已完成；`u-dma-buf/ACP` 受内核阻塞）
1. **消除 `O_SYNC` 67.5 MB/s 拷贝瓶颈（用户态已实现，受 `4.9.0-xilinx` 内核限制）**：
   - 用户态已实现 `u-dma-buf` 缓存所有权同步与地址校验（`QWEN_PL_UDMABUF`），但当前板卡 `4.9.0-xilinx` 无 `/dev/udmabuf` 设备节点与内核构建树，目前仍走保留 DDR `O_SYNC` 路径（`64t result_copy_ms` 实测约 `496 ms`）。打通 `u-dma-buf` 内核模块或硬件 `ACP` 仍是后续最直接的系统优化项。
2. **锁定 `128 MB Embedding` 与压低 `LM Head` 耗时（已完成）**：
   - 已通过 `mlock` 驻留（`QWEN_PIN_HEAD=1`）消除 6 秒冷态缺页，并实现 **8-bit 输出头 `head_q8.bin`** + ARM 双核流式 top-k，将 `LM Head topk` 从 `184.5 ms` 降至 **`~56 ms`**（q8_shadow.log 验证 `top1=1` 一致）。
3. **同会话切比特流（已完成）**：
   - 已实现 `Prefill ↔ Decode` 同会话 `125 MHz` 切换，实测切换耗时 **`73–89 ms`**，`64t TTFT` 从 `35.1 s / 12.25 s` 降至 `6.91 s`，Decode 保持 `~482 ms/tok`。
4. **验收状态**：Decode 已跨过 `588 ms/tok (1.70 tok/s)` 门槛，达到稳态 **`~482 ms/tok`（5 步均值 `2.00–2.02 tok/s`）**。

---

### Phase 2：PL 微架构收敛与主机乒乓重叠（`prefill_fifo125` + `resident` 已上线；硬件链式队列未做）
1. **Prefill 双输出块 FIFO 流式重叠（已上线 `rprefnext / prefill_fifo125.bit`）**：
   - Vivado 12:47:22 编译通过 `125/166.67 MHz` 整板 bitstream（`140/140 BRAM36`, `206/220 DSP`, `WNS +0.025 ns`）。
   - 实板 [system_prefill_resident.log](../pfsys_next/logs/system_prefill_resident.log) 显示 `64t` PL 周期从 `342.43M` 降至 **`242.59M` 拍**，`projection_ms` 从 **`2827.3 ms` 降到 `2030.5 ms`**。
2. **PS–PL `resident` 双槽乒乓调度（已上线）**：
   - 弃用曾导致权重重读翻倍（`954 MB`）的 `32+32` 切块，改用双 `XQ/SCALES` + 双输出槽的 `resident` 调度：权重保持单遍 **`504,987,648 B`**，`64t` 重叠了 **`32.0M` 拍 GDN + `42.2M` 拍打包（约 `594 ms`）**。
3. **延续项（未做）**：`scale_rows` 2-lane 缩减与硬件链式描述符队列（替代主机 `150–196` 次逐次 `launch`）尚未实施。

---

### Phase 3：Decode 独立通路深度优化（默认 `decode125` 投影约 `238 ms`，整机约 `465 ms/token`）
1. **合组流水核 `rdecnext / decode_group125.bit`（已否决）**：
   - 虽通过 `125 MHz` 时序（WNS `+0.925 ns`, `24.5/140 BRAM36`）并支持单次提交 `Gate/Up` 与 `QKV/Z`，但实板 `compute_cycles` 从原 `decode125` 的 `27.95M` 升至 **`34.12M` 拍**（`238 ms → 283 ms`），已撤下并保留原 `decode125.bit`。
2. **片上 FFN 融合核 `decode_ffn_buffered`（已上板验证，性能回退）**：
   - 数值与续轮 KV 校验通过。双 HP 平均每请求只读 16 B，投影涨到 1.03 s，整机约 1.26 s/token。修复版使用固定 AXI 端口基址、矩阵偏移和显式 burst，整机实测据实际读请求与时延验收。
3. **下一步计划**：
   - 打通 `u-dma-buf`/`ACP` 小缓冲缓存路径，继续检验宽突发融合核。Q8 LM Head 已在扩大 DMA 窗口后下沉 PL，热态约 37–38 ms。

---

### Phase 4：按完整片上 BRAM 总账探索跨层分块与融合（条件触发，目前 `140/140 BRAM36` 已满）
**资源前置条件**：`rprefnext (prefill_fifo125.bit)` 已占用 **`140 / 140 BRAM36 (100%)`、`206 / 220 DSP (93.64%)`** 且 `166.67 MHz` 域 WNS 仅 **`+0.025 ns`**，不重构缓冲无法直接在 Prefill 核上继续叠加功能。
1. **必须带“部分和 + 激活 + 权重缓存”联合算清楚的 `Tile-K` 与行分块方案**：
   - 教训明确：`Tile-K = 512` 缩小的是输入 `xq`，但 **不能对 `6144` 行 × `64` token 保留全量 FP32 部分和（需要 `1.5 MiB`，超出全片 ~630 KiB BRAM 总量）**；
   - 必须把 **`K_tile` + 输出行块 `M_tile`（例如一次算 `M_tile = 16/32/64` 行，按 K 块外循环累计部分和，或流式按块写回/融合）+ 权重读取次数的乘积** 一起算进资源与带宽账本，确认净省出的 BRAM36 足够容纳部分和与中间缓冲后再动手。
2. **关于主频提升与量化探索的硬件约束**：
   - **`W8A16` 路线**：物理上限为 `1 MAC/DSP`，实际靠优化关键路径提升布线频率；
   - **`W8A8` 降精度路线（若未来单独验证无损精度）**：鉴于 `DSP48E1` (`25×18`) 无法套用 `WP486` (`27×18` DSP48E2) 18 位间隔直接做长累加（16 位间隔最大正和 `32768` 已溢出低位有符号 16 位），若要做双路乘加**必须从头设计带周期性截断/拆包或借位修正的自定义 DSP 原语 RTL**，不能在算力预算里直接按“2 MAC/拍”计算。
3. **FFN 片上融合与长尾算子**：依据 Qwen3.5 清单，**FFN 占 150 个投影权重的 `53.2%`**；若 `M_chunk` 局部块能与 `gate + up + SiLU` 在可控 BRAM 内片上直通，且不因频繁重读激活或增加部分和 DDR 写回抵消收益，再做片上融合；否则继续把重心留在非投影开销与 GDN 上。

---

## 4. 风险门控与验证检查清单
1. **每次改硬件必须过四重门控**：`-60` 不等 `xscale` 反例 + 真实层权重 `max_abs = 0` + `Vivado impl_1` 实测 `WNS > 0 / WHS > 0` + 综合报告实测 BRAM/DSP 账（含输入、部分和与输出重排缓冲全部 BRAM）。
2. **带宽、频率、算力按整区间与物理规格计算**：不用 `read_compute_cycles` 局部重叠区间推整机带宽；不用 `DS187 FAXI_MAX` 当作核主频；不用 `WP486 DSP48E2` 双 MAC 系数直接套 `DSP48E1`。
3. **`S_AXI_ACP` / 缓存一致性端到端验证**：读侧核对 `ARUSER/ARCACHE`，写侧核对 `AWUSER/AWCACHE`，配合可缓存 CPU 映射与所有权同步函数；未验全之前一律用实测稳定的 `O_SYNC` 基准作为对照组。
4. **先处理外围拷贝、`LM Head` 与 `linear_cpu`，再做复杂 RTL 叠加**：`pfdecode` 实测显示 `465 ms/tok` 在投影之外，`pfphase3` 实测显示 `~42%` Prefill 耗时在 `linear_cpu + result_copy`，外围优化优先级更高。

## 5. 125 MHz 后的整机集成计划

用同一会话、同一模型、同一板卡，把以下路径分阶段集成。验收同时记录首 token、首个 Decode 步、稳态生成、每个 HP 口实际收包字节、常驻内存和同会话 KV/GDN 状态。新路径经数值与系统收益门控后才进入默认入口，独立算子记录入账。

| 路线 | 实施与整机验收 | 当前状态（12:50 收口） |
| --- | --- | --- |
| 8-bit LM Head | 独立输出表保留 BF16 输入嵌入，ARM 双核流式 top-k，贪心和采样都走同一张候选表。检查实际生成位置的 top-1/top-k、全序列 token、稳态时延和 4096 可用内存。PL 移植以 DDR 表容量和净收益为门控。 | **已上线默认启用**（`56 ms`，`top1=1`，PL 移植未做） |
| 同输入投影合并 | 共用 XQ，一次提交连续输出。扩展 Decode 单次容量至 8192 行，覆盖 Gate/Up 与 QKV/Z，记录启动次数、HP 字节和单步时长。 | **驱动/RTL 已验证，新核实测变慢未启用**（保留原分批提交） |
| PS–PL Ping-Pong | 双 XQ/SCALES 与双输出槽，单批内保留所有 token。QKV 与 GDN 门值、z 与 GDN 递推并行。FFN 按输出行分组，将下一组投影与上一组 SwiGLU/A16 打包交错。整机验收同时检查 TTFT、实读字节与续轮状态。 | **已上线默认启用**（`QWEN_PL_PINGPONG=resident`，叠入 `74.2M` 拍、单扫 `505 MB`） |
| PL Ping-Pong | Decode 把行归约移到独立流水级，双 FIFO 交错输出两半行；Prefill 验证相同容量的双输出 tile，并核对下一行权重 FIFO 覆盖。C/RTL 校验独立块缩放、边界和输出布局，布线通过 setup、hold、CDC 检查后测板。 | **Prefill FIFO 已上线**（`2.031 s`）；**Decode Ping 已否决**（`34.12M` 拍退化） |
| DMA 小缓冲缓存化 | 权重仍在高 DDR。为低 DDR 输入/输出接入 u-dma-buf 及明确的缓存所有权同步，检查所用内核支持，测净读回和提交收益。ACP 是独立硬件分支。 | **用户态已写完，因 `4.9.0-xilinx` 缺设备节点暂缓** |
| FFN 片上直通 | 复用同输入 Gate/Up，验证 SwiGLU 与分块量化，再到 Down。Decode 先验证数据流，Prefill 同时核算完整 K=1024 激活驻留、双 tile 分银行和 Down 的消费。 | **`decode_ffn_buffered` 已过 HLS 与联仿，未测板**；Prefill 受 BRAM 满额限制未做 |
| GDN 分块 | 按实际门控 DeltaNet 公式做块内求解和块末状态更新，比较 8/16/32/64 块的输出、终态与运行时间。 | **C/NEON 已实板验证并默认启用 16-token 块**。64 token 的单层内核 99.5 → 76.6 ms，整机 TTFT 6.983 → 6.510 s。 |
| Prompt Lookup | 贪心候选逐位置验证，接受前缀、拒绝回退，验证续轮状态与输出一致。净速率计入多行输出投影、状态保存及镜像切换。 | **已做成可选开关**（`QWEN_PROMPT_LOOKUP=1`，重复文本 `497→448 ms/tok`） |

首轮 125 MHz 结果。8-bit 输出头热态约 56 ms，实际混合会话切换后约 473–478 ms/token，跨轮 KV 前缀校验通过。32+32 同会话试验的 64-token 首字为 7.63 s，Q8 常规路径为 8.17 s，HP 权重接收字节从约 505 MB 升至 954 MB。

### 5.1 已上线的组合与实板取舍

- 默认 PL 入口指向 `/mnt/qwen/pfsys_next`，使用 125 MHz FIFO Prefill、原 125 MHz 独立 Decode、Q8 输出头、单扫权重的 `resident` 调度、PS 融合 SwiGLU/A16 打包和后台 DMA 等待让出 CPU。整机实测为 22/64-token 首字 2.883/6.910 s，续轮首字 2.593 s，稳态 Decode 约 482–486 ms/token，生成 ID 一致，续轮 KV 前缀逐值通过。
- 64-token 的 HP0/HP2 实际接收 256,475,136/248,512,512 B，总计 504,987,648 B。196 次投影提交包含 FFN 按行拆分，行范围无重叠。原镜像和 32+32 参照为 273 次提交、954,056,704 B、首字 7.402 s。64-token 的 GDN 和打包区间分别覆盖约 0.256 s 和 0.338 s 的 PL 点积周期。
- Prefill FIFO 在 125 MHz 核和 166.67 MHz HP0/HP2 下通过布线。WNS +0.025 ns，WHS +0.026 ns，最小总线偏斜余量 +5.007 ns。整板使用 140/140 BRAM36 和 206/220 DSP。实板 64-token 的投影时间从原镜像的 2.827 s 降到 2.031 s。
- 新 Decode 125 MHz 已通过时序和数值，Gate/Up、QKV/Z 各只提交一次。实板分别为 526–532 ms/token（沿用原提交）和 563–568 ms/token（合并提交），默认继续使用原 Decode 镜像。新版 SRAM 汇集输出与片上 FFN 已通过 C/RTL 联仿，实板收益尚未测定。
- Prompt Lookup 已验证接受和拒绝回放。重复文本用例在 11 步内从 497 降到 448 ms/token，输出与状态长度一致，配置为可选。
- u-dma-buf 小缓冲路径已实现缓存所有权切换和地址范围校验。当前 4.9.0-xilinx 板端没有 DMA 设备节点或匹配的模块构建树，暂由已验证的保留区映射服务。

### 5.2 小批草稿验证与 Decode 带宽预算

最近上线镜像的稳态为 482–486 ms/token。64-token 会话的典型 Decode 步包括 238 ms PL 投影、35 ms 打包、28 ms 读回、74 ms GDN CPU 和 9 ms Attention CPU。Q8 输出头约 56 ms 来自独立热态测速。各数字对应不同采样区间，不直接作为一份可精确相加的端到端账单。

| 项目 | 已验证或推导 |
| --- | --- |
| 单 token PL 权重 | 被计数的 mantissa 为 497,025,024 B / 238 ms = 2.09 GB/s。指数走 inputs AXI。195–210 ms 对应 mantissa 2.55–2.37 GB/s。现有 `decode_ping` 在板上已出现净退化，6.99M 周期不能直接记作可消除停顿。 |
| Q8 输出头 | 67,371,008 B / 2.2–2.4 GB/s = 28–31 ms，仅含表读取。512 MiB 高位 DMA 窗口扣除 4 MiB I/O 和模型清单里的 504,791,040 B 投影权重后余约 27.9 MB，距常驻 Q8 表还差 39.5 MB，分段提交仍需要 DMA 可达的物理内存。 |
| PS 外围 | ACP 可测试缓存一致的小结果槽，但共享 DDR；GDN、Attention 和相邻层之间仍各自受实际依赖限制。320–365 ms/token 是条件目标，验收以完整生成计时为准。 |
| 小批点积和精度 | `QWEN_VERIFY8` 使用 8 个 token × 16 个权重/cycle，保留 W8A16 的四路块内点积和逐块 FP32 缩放顺序。合法输入为 1–8 个位置，其中位置 0 是待提交的当前 token。 |
| 小批吞吐 | 16 B/cycle × 125 MHz = 2.00 GB/s 内核吞吐上限。约 505 MB 对应约 252 ms 的理想读算时间。300 ms 预算对应约 1.68 GB/s 的有效速率。整轮应计入输出头、GDN、切镜像、拒绝回放，并按实际提交 token 数计吞吐。 |

8 位置算子通过 C/RTL 联仿。64×1024 的 4/8 位置分别为 6,625/7,917 拍，3×3584 的 7 位置为 8,459 拍，输出逐值一致。缩放级靠交错两行做到 II=4，HLS 估算关键周期为 7.875 ns，估算用量为 190 DSP、225 BRAM18。以上为局部 RTL 验证，包含模拟 AXI 和激活加载的时间。双 HP 吞吐与整轮 300 ms 投影目标由实板计数判断。

实板验证镜像通过 125 MHz setup/hold，WNS +0.215 ns，WHS +0.031 ns，整板用了 81 BRAM36 与 190 DSP。完整 8 位置投影为 631.5 ms，HP 合计 504,987,648 B。强制全命中 8 个输出为 1.976 s，首位失配回放为 2.419 s。有效带宽仍约 0.80 GB/s。后续读通路针对按行读权重、指数、下一行的顺序提交，考虑每个 HP 连续读取半张矩阵，计算按 64-element block 交错两半行。将整板时间和队列停顿纳入验收。

Q8 输出头可以复用投影的点积部分。输入按现有规则先量化到 ±127，PL 用全 134 的权重指数和单位激活块比例输出整数点积。宽 1024 时极值为 16,516,096，逐块加和仍在 FP32 精确整数范围内。每个词条最后按现有顺序乘 `activation_scale * row_scale`。本地整数参考与极值检查已通过，尚需 DMA 内存与实板时延验证。

### 5.3 内存与板载环境的下一阶段

1. 给 Q8 表预留高位 DDR。临时 U-Boot 已验证 `mem=464M` 和 `qwen,dma-window=<0x1d000000 0x23000000>`。PL 端占用 64 MiB Q8 mantissa 和 96 KiB 共享单位指数，ARM 保存词条 scale，每次用 11 段计算词表。ARM 与 PL 的实板候选 ID 和分数逐值一致。热态输出头为 37–38 ms，整机后续 464–466 ms/token，22/64-token 首字为 2.924/6.927 s，续轮 KV 前缀校验通过。入口按可用 DMA 容量选择输出头，临时内存配置在断电或常规启动后需要重新建立。
2. 给小 DMA 槽留低位 CMA。当前 Debian 8、`4.9.0-xilinx` 临时启动读回 `CmaTotal=32768 kB`。原 16 MiB 配置的一次空闲快照可用约 5.4 MiB。板上 `CONFIG_MODVERSIONS=y` 且没有 `build` 构建树，已保留实际内核配置。配齐同一内核的源码及模块符号 CRC 后，用上游静态设备参数 `udmabuf0=4194304` 分配 4 MiB 低 DDR，验收 DMA 地址、非一致标志和读写方向同步，再开启 `QWEN_PL_UDMABUF`。
3. Debian 清理仅做已证实无当前用途的服务。已确认没有 NFS 挂载、开机挂载项或导出，关闭 `rpcbind.service` 后 SSH 和 `ttyPS0` 仍在线。板上课题使用的串口、网络、设备枚举、日志和已配置的维护任务保留。
4. 分别验收 `decode_ffn_buffered` 的生成性能与硬件描述符。描述符先覆盖同一输入下可以独立完成的投影，GDN、Attention、残差和 FFN 之间依然需要遵守数据依赖。片上 FFN 的 Tile-K 方案同时核算当前激活、Down 部分和、尺度与双缓冲所占的物理 BRAM，并用全模型扫描字节检查权重重读。

`decode_ffn_buffered` 已出 bit 并上板。125 MHz 下 WNS +0.433 ns，WHS +0.036 ns，整板用 131 DSP 和 33 BRAM36。Gate/Up、QKV/Z 合并的数值、整段生成 ID 及续轮 KV 校验通过。Decode 提交数降到 84，打包和读回降到约 21 ms 和 15 ms。双口实际各读 248,512,512 B，但每口请求数从 242,688 增至 15,532,032，平均 payload 从 1,024 B 降到 16 B。Vitis 的综合日志也没有推导出这两路权重读 burst。整机约 1.26 s/token，默认采用原 `decode125` 与新 PL Q8 输出头。恢复 burst 是该融合核的下一项验收。

显式 burst 分支使用 `hls::burst_maxi`，Gate/Up 和 Down 共用两个固定端口基址，阶段之间只传矩阵 beat 偏移。常规 Decode、奇数行、8192 行边界以及完整融合 FFN 通过 C/RTL 联仿。XSim 的前 100 μs 抽样中，HP0 平均每个握手请求为 1024 B，HP2 为 1020.6 B，均出现 64-beat 请求且无跨 4 KiB 的请求。波形统计由 `decode_ffn_buffered/probe_bursts.py` 复现。

显式 burst 版已通过 125 MHz 整板时序并上板。每个权重端口每步维持 248,512,512 B，读请求恢复到 242,688 次，即平均 1024 B。投影从约 1,029 ms 降到 286 ms，稳态从约 1,261 ms 降到 506–509 ms/token，生成 ID 与续轮 KV 均通过。默认 `decode125` 的投影约 238 ms，PL Q8 输出头约 37–38 ms，整机约 465 ms/token，当前仍有净优势。显式 burst 版的同一 Q8 输出头约 44.6 ms，表明剩余差距也出现在常规 T=1 投影的读算路径。修复镜像以 `QWEN_PL_FFN_BURST=1` 可选启用。

初版描述符每条保存权重、指数和结果偏移，以及输出行数。每组共用已量化输入与列数。仅合并可并行的投影，24 层每层需要四组提交，对应约 96 组。FFN 在 PL 完成 Gate/Up→SwiGLU→Down 后，每层有机会减到三组。组边界仍保留 CPU 侧 GDN、Attention 和归一化的真实依赖，队列需检查所有输入、权重和输出区间。

按 `T=64, K_tile=512, M_tile=128` 预算，A16 激活为 64 KiB，四路 FP32 部分和为 128 KiB，两块 INT8 权重为 128 KiB，双份指数另需 2 KiB。这 322 KiB 还没计入激活尺度、结果 FIFO、BRAM 分银行损耗和 FFN 中间值。若同时保留 64×1024 的四路 Down 部分和，仅这一项就要 1 MiB，需要继续限制输出行或 token 范围，并检查由此产生的权重重读。

优先用 8 位置镜像验证片上 FFN 的存储形状。该镜像整板还余 59 个 BRAM36，原始容量约 265.5 KiB。8×3584 的 A16 中间值与块尺度约 57.8 KiB，8×1024 的四路 FP32 Down 部分和约 128 KiB。合计约 185.8 KiB，剩余空间用于权重块、缓冲与分银行损耗，实际放置占用由综合确认。
