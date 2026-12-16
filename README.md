# Qwen3.5-0.8B on ALINX AX7020

An end-to-end inference system for Qwen3.5-0.8B on the **ALINX AX7020 (Zynq-7020)**. It retains all 24 model layers, including 18 Gated DeltaNet layers and six full-attention layers. Linear projections use BFP8 weights and INT16 activations, with the vocabulary remapped to 65,536 entries. The runtime supports a 4,096-token context and reuses the KV cache across chat turns.

The ARM Cortex-A9 handles tokenization, normalization, Gated DeltaNet, full attention, and sampling. The FPGA handles prefill and decode projections and can accelerate the Q8 output head when the DMA window is large enough. The processing system (PS) and programmable logic (PL) overlap work and data movement through asynchronous double buffering.

## 1. Board performance

| Board configuration | 22-token TTFT | 64-token TTFT | Steady-state decode |
| --- | ---: | ---: | ---: |
| 512 MiB Linux memory window, ARM Q8 output head | 2.883 s | 6.910 s | 482–486 ms/token (about 2.01 tokens/s) |
| 464 MiB Linux memory window, PL Q8 output head, paired prefill dispatch, native KV prefill | 2.748 s | 6.410 s | 460.9–462.3 ms/token (about 2.17 tokens/s) |

Prompt lengths include the ChatML tokens passed to the model. Time to first token (TTFT) uses the `first` measurement. Steady-state decode averages the steps after switching from the prefill bitstream to the decode bitstream. With the 464 MiB configuration, appending 18 tokens to a 69-token cached prefix yielded a TTFT of **2.301 s**. The test also checked that the cached prefix was preserved.

On a synthetic 4,096-token input, the six C attention layers took 209.68 ms, down from 420.89 ms, with bit-identical outputs.

## 2. Hardware platform

| Component | Configuration and measurements |
| --- | --- |
| SoC | XC7Z020-2CLG400I with a dual-core Cortex-A9 clocked at approximately 766.67 MHz |
| PL resources | 53,200 LUTs, 106,400 flip-flops, 140 BRAM36 blocks, and 220 DSP48E1 slices |
| DDR3 | 1 GiB, 32-bit bus, approximately 1,066 MT/s, 4.27 GB/s theoretical peak |
| AXI HP | HP0 and HP2, each 64 bits wide at 166.67 MHz, with a combined interface peak of 2.67 GB/s |
| PL projection clock | 125 MHz |
| Decode weight bandwidth | Approximately 1.97–2.09 GB/s of effective bandwidth over the full projection time |

HP0 and HP2 access memory through separate DDR controller ports. The 150 BFP8 projection matrices total about 505 MB, with one shared exponent byte for every 64 INT8 weights. Weights remain in reserved DDR throughout the chat session. Prefill reuses weights across tokens in a batch, while decode distributes weight reads across both HP ports. [Reproduction and board measurements](REPRODUCE.md)

## 3. Inference architecture

| Module | Implementation |
| --- | --- |
| Prefill | `prefill_fifo125.bit` reuses weights across tokens and emits contiguous `[T, M]` output tiles. In 125 MHz hybrid mode, projection batches of 17–24 tokens can use `prefill8_paired125.bit`. |
| Decode | `decode125.bit` uses row-parallel GEMV for single-token decode. HP0 and HP2 read separate weight partitions. |
| PS–PL scheduling | Asynchronous double buffering overlaps projection dispatch, activation preparation, and output consumption. Some GDN, SwiGLU, and packing work runs on the CPU alongside PL projections. The runtime switches between prefill and decode bitstreams through PCAP within the same chat session. |
| KV cache | Paged storage holds keys and values for the six full-attention layers. Native C kernels use NEON and OpenMP, support up to 4,096 tokens, and reuse the cached prefix on follow-up turns. |
| Q8 output head | ARM runs the output head with the 512 MiB Linux window. With a 560 MiB reserved DMA window, the PL can scan Q8 weights in segments, taking about 37.5 ms per decode step after warm-up. |
| Performance counters | PL registers track HP0 and HP2 read requests, bytes transferred, compute cycles, and cycles with concurrent reads and compute. |

```text
ARM Cortex-A9
ChatML / Tokenizer / Gated DeltaNet / Paged Attention / Sampling
               |
       Activations and results
      Asynchronous double buffering
               |
  PL Prefill GEMM / Decode GEMV / Q8 projection
               |
        HP0 + HP2 / Reserved DDR
```

## 4. Build and run

Place the Qwen3.5-0.8B model snapshot in `model/` on the build machine, export the board artifacts, and download the prebuilt 125 MHz bitstreams from [GitHub Releases](https://github.com/lens365/AX7020-Qwen3.5/releases/tag/v1.0.0) into `bitstreams/`:

```sh
python tools/export_model.py --model model --output artifacts
gh release download v1.0.0 -R lens365/AX7020-Qwen3.5 -p '*.bit' -D bitstreams
```

Copy the repository (with `bitstreams/*.bit`) and the exported `artifacts/` to the AX7020. After booting with the required device tree, DMA window, and clocks, run these commands from the repository root:

```sh
make -C pfsys_next/runtime
python3 pfsys_next/runtime/program_pl.py bitstreams/prefill_fifo125.bit
QWEN_PL=1 sh ./chat_platform --ctx 4096
```

The [reproduction guide](REPRODUCE.md) covers dependencies, the device tree, the DMA layout, and bitstream rebuild commands. Set `QWEN_DATA_DIR` or `QWEN_BITSTREAM_DIR` to use a different directory for model artifacts or bitstreams.

| Directory | Contents |
| --- | --- |
| [pfsys_next/runtime](pfsys_next/runtime/) | Board chat application, inference runtime, C/NEON kernels, and PS–PL interface |
| [pfsys_next/prefill_fifo](pfsys_next/prefill_fifo/) and [dgfixed](dgfixed/) | Prefill and decode HLS C++, build scripts, and performance counter RTL |
| [bitstreams](bitstreams/) | Download instructions for prebuilt 125 MHz bitstreams (hosted on Releases) |
| [tools](tools/) and [vocab](vocab/) | Model conversion, 64K vocabulary export, and shared Vivado `ps7_params.tcl` |
| [tests](tests/) | On-board validation, profiling, and GDN chunk parity scripts |
| `pfsys_next/logs/` and [evidence](evidence/SUMMARY.md) | Board measurements, Vivado utilization reports, and timing summary |

## 5. Design references

| Reference | Topic |
| --- | --- |
| Google TPU Scaling Book | Roofline analysis, weight bandwidth, and batch size |
| Apache TVM VTA, UC Berkeley Gemmini | Decoupled load, compute, and store, with on-chip buffering and reduction |
| NVIDIA CUTLASS / CUDA | Asynchronous pipelines, double buffering, and epilogues |
| `llama.cpp` CUDA backend | Small-batch GEMV and batched quantized matrix multiplication |
| EwokOS KUDA | Shared buffers, asynchronous submission, and kernel scheduling |
| `u-dma-buf`, AMD Zynq-7000 TRM (UG585) | DMA buffers, cache synchronization, and PS–PL interfaces |
| deepseek infra | Overlapping host-side work with accelerator compute |
| MiniMax Lightning Attention | Chunked computation for linear attention |

## 6. Limitations

- PL execution requires the AX7020 boot configuration. When expanding the DMA window, update the Linux memory settings and the device tree together so the physical regions stay disjoint. [Board setup](REPRODUCE.md)
- The 64K vocabulary favors common Chinese, English, and code tokens. Some characters or symbols may change during an encode/decode round trip. [Model artifacts](REPRODUCE.md#生成模型文件)

## License

Original project code is licensed under the [Apache License 2.0](LICENSE). Third-party components retain their original terms. The included bitstreams target the AX7020 and are subject to the [AMD tools license terms](https://download.amd.com/docnav/documents/eula/end-user-license-agreement_2026.1.pdf). Obtain the checkpoint from the [upstream Qwen3.5-0.8B model repository](https://huggingface.co/Qwen/Qwen3.5-0.8B).
