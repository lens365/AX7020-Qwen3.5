
# AX7020 复现说明

下面的命令对应公开仓库的相对路径，覆盖模型导出、板端启动和位流重建。

## 生成模型文件

在构建机安装 Python 3、NumPy、PyTorch、Transformers 和 Safetensors。下载 [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) 的模型快照到 `model/`，保留 tokenizer 文件、配置、索引和 safetensors 分片。在发布目录中执行：

```sh
python tools/export_model.py --model model --output artifacts
```

导出器支持官方索引指向的单分片文件，也接受文件名为 `model.safetensors` 的同一份权重。将下列文件同步到板上发布目录的 `artifacts/`，或者将 `QWEN_DATA_DIR` 指向板上已有的同格式产物目录。

| 文件 | 用途 |
| --- | --- |
| `tokenizer_64k.bin` | 64K 词表与 BPE 合并规则 |
| `embedding_64k.bin` | BF16 输入嵌入及 CPU 输出头后备表 |
| `qwen35_weights_64k.bin` | BFP8 投影与 BF16 小张量 |
| `qwen35_weights_64k_manifest.json` | 张量形状与偏移 |
| `head_q8.bin` | Q8 输出头 |

64K 剪裁偏向常见中文、英文和代码 token。当前导出格式在一些原始字节条目上会生成替换字符，其他语种和符号的往返编码可能有损。

## 在板上运行

板上需要 ARMv7 hard-float 版 Debian、Python 3、NumPy 和含 OpenMP 的 GCC。用板上 GCC 编译本地库，从而匹配实际用户态 ABI：

```sh
make -C pfsys_next/runtime
sh ./chat_platform --ctx 256
```

启用 PL 前，使用包含 [Qwen 设备树片段](pfsys_next/runtime/ax7020-prefill.dtsi) 的 AX7020 测试启动配置，保证 DMA 窗口不与 Linux System RAM 重叠。片段给出 512 MiB 的临时布局，配合 `mem=512M clk_ignore_unused`。完整把 Q8 Head 放进 PL 还需要更大的高位 DMA 窗口。历史实板配置为 `mem=464M` 和 `qwen,dma-window = <0x1d000000 0x23000000>;`，地址必须与片段中的启动参数一起匹配。小窗口会自动选 ARM Q8 Head。PL 模式需要能访问 `/dev/mem` 和 `/dev/xdevcfg` 的账户，由该 AX7020 的启动固件配置 125 MHz FCLK0 和 166.667 MHz FCLK1。

预编译的 125 MHz 位流托管在 [GitHub Releases (`v1.0.0`)](https://github.com/lens365/AX7020-Qwen3.5/releases/tag/v1.0.0)，下载到 [bitstreams](bitstreams/README.md) 目录后再加载运行：

```sh
gh release download v1.0.0 -R lens365/AX7020-Qwen3.5 -p '*.bit' -D bitstreams
python3 pfsys_next/runtime/program_pl.py bitstreams/prefill_fifo125.bit
QWEN_PL=1 sh ./chat_platform --ctx 4096
```

启动脚本以自身所在目录为基准定位运行时、模型与位流，通过 `QWEN_DATA_DIR` 和 `QWEN_BITSTREAM_DIR` 可分别覆盖数据与位流位置。混合路径默认可在 FIFO Prefill、适用于部分短提示的配对 Prefill、单 token Decode 之间切换。板上的一次实测可跑 [board_chat_profile.py](tests/board_chat_profile.py)，使用与聊天相同的环境变量，并设置 `QWEN_PL_PROFILE=1`。

## 重建位流

使用带 Zynq-7000 器件支持的 AMD Vitis HLS 和 Vivado。随包提供的时序报告来自 2026.1。以下为 POSIX shell 的命令，在发布目录执行。

```sh
# FIFO Prefill
vitis-run --mode hls --tcl pfsys_next/prefill_fifo/build.tcl
vivado -mode batch -source pfsys_next/prefill_fifo/prefill_bd.tcl

# Decode 基础工程和 125 MHz 重定时
vitis-run --mode hls --tcl dgfixed/build.tcl
vivado -mode batch -source dgfixed/prefill_bd.tcl
vivado -mode batch -source dgfixed/retime125.tcl
```

配对 Prefill 构建时，分别为 HLS 设置 `QWEN_PREFILL8_WIDE=prefill8_paired_compact`，为 Vivado 设置 `PREFILL_HLS_BUILD=prefill8_paired_compact`。Verify8 使用 `pfsys_next/prefill_fifo/verify8.tcl`，Vivado 选择 `PREFILL_HLS_BUILD=verify8_final`。不同 Vivado 构建可用 `PREFILL_VIVADO_DIR` 指定独立输出目录；PS7 参数定义统一复用了 [tools/ps7_params.tcl](tools/ps7_params.tcl)。预编译位流见 [bitstreams](bitstreams/README.md)（托管于 Releases）。

可选的真实权重仿真用 `AX7020_HLS_CHECK=csim` 或 `AX7020_HLS_CHECK=cosim` 运行 HLS 脚本。默认读 `artifacts/qwen35_weights_64k.bin`，`AX7020_WEIGHTS` 可覆盖。Windows Vitis 若在 RTL cosim 链接时报工具链兼容问题，可编译 [GNU ld 兼容包装器](tools/gnu_ld_compat.c)。`AX7020_HLS_LINKER` 指向包装器，`AX7020_GNU_LD` 指向 Vitis 自带的 GNU ld。

## 源码与位流

现用投影核全部由 HLS C++ 生成，性能计数器 RTL（`prefill_perf.v`）与各自工程 Tcl 放在一起。HLS 导出目录的 `hdl/verilog/` 包含生成的 RTL，`component.xml` 可用于 Vivado IP Catalog。

| 镜像 | 发布文件名 | 硬件源码入口 |
| --- | --- | --- |
| FIFO Prefill | `prefill_fifo125.bit` | [prefill_projection.cpp](pfsys_next/prefill_fifo/prefill_projection.cpp) |
| 配对 Prefill | `prefill8_paired125.bit` | [build.tcl](pfsys_next/prefill_fifo/build.tcl) |
| Verify8 | `verify8_125.bit` | [verify8.tcl](pfsys_next/prefill_fifo/verify8.tcl) |
| Decode | `decode125.bit` | [decode_gemv.cpp](dgfixed/decode_gemv.cpp) |

位流针对 ALINX AX7020。AMD IP、生成的 IP 包和 Vivado 检查点通过本机工具重建。资源占用与时序摘要见 [evidence/SUMMARY.md](evidence/SUMMARY.md)（完整 Vivado 报告包附在 Release `v1.0.0` 中）。

## 已保留的板测证据

| 项目 | 样例结果 | 原始记录 |
| --- | --- | --- |
| 混合聊天，512 MiB Linux 内存窗口 | 22/64 输入 token 首字 2.883/6.910 秒，稳态生成 482–486 ms/token | [ARM Q8 输出头日志](pfsys_next/logs/system_prefill_resident.log) |
| 混合聊天，464 MiB Linux 内存窗口 | 22/64 输入 token 首字 2.748/6.410 秒，续轮首字 2.301 秒 | [PL Q8 输出头日志](pfsys_next/logs/system_kv_prefill_board.log) |
| 稳态生成 | 64-token 提示后约 460.9 ms/token，约 2.17 token/s | [整机日志](pfsys_next/logs/system_kv_prefill_board.log) |
| 4096-token KV | 六个 Full Attention 层的合成输入测试从 420.89 ms 降至 209.68 ms，输出逐位相同 | [内核日志](pfsys_next/logs/kv_native_board.log) |
| KV 跨边界 | 合成 KV 前缀 2047→2050 和 4095→4096 两条路径通过前缀完整性校验 | [长上下文日志](pfsys_next/logs/system_kv_long_board.log) |
| 构建证据 | 125 MHz 位流资源占用与时序汇总 | [Vivado 摘要](evidence/SUMMARY.md) |

日志中的 `/mnt/qwen` 是实板挂载点。混合入口默认使用 `decode125`。

