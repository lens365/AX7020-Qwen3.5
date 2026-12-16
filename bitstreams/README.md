# Prebuilt AX7020 Bitstreams

Prebuilt 125 MHz PL bitstreams (`xc7z020clg400-2`) are distributed via GitHub Releases (`v1.0.0`) rather than tracked in Git.

Download all five `.bit` files into this directory before running PL inference on the board:

```sh
gh release download v1.0.0 -R lens365/AX7020-Qwen3-5 -p '*.bit' -D bitstreams
```

Or download individually from [GitHub Releases](https://github.com/lens365/AX7020-Qwen3-5/releases/tag/v1.0.0):

| Bitstream | Role | Source |
| --- | --- | --- |
| `prefill_fifo125.bit` | Default 125 MHz FIFO prefill | [`pfsys_next/prefill_fifo/prefill_projection.cpp`](../pfsys_next/prefill_fifo/prefill_projection.cpp) |
| `prefill8_paired125.bit` | Paired short-batch prefill (`17-24` tokens in `auto` mode) | [`pfsys_next/prefill_fifo/build.tcl`](../pfsys_next/prefill_fifo/build.tcl) |
| `decode125.bit` | Default 125 MHz single-token decode GEMV | [`dgfixed/decode_gemv.cpp`](../dgfixed/decode_gemv.cpp) |
| `verify8_125.bit` | Optional 8-position verification (`QWEN_PL_VERIFY8=1`) | [`pfsys_next/prefill_fifo/verify8.tcl`](../pfsys_next/prefill_fifo/verify8.tcl) |
| `prefill125_existing.bit` | Fallback prefill (`QWEN_PL_PREFILL_NEXT=0`) | Prebuilt baseline |

See [REPRODUCE.md](../REPRODUCE.md) for rebuilding bitstreams locally with AMD Vitis HLS and Vivado.
