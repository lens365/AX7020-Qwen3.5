# Vivado Place, Route, and Timing Summary

Post-route implementation summaries for the active 125 MHz ALINX AX7020 (`xc7z020clg400-2`) bitstreams, generated with Vivado `v.2026.1` (`clk_fpga_0 = 125.000 MHz`, `clk_fpga_1 = 166.667 MHz`).

The four raw utilization reports remain in this directory. Full per-path `timing_summary_routed.rpt` and `bus_skew_routed.rpt` dumps are archived in `evidence-reports.zip` on [GitHub Releases (`v1.0.0`)](https://github.com/lens365/AX7020-Qwen3.5/releases/tag/v1.0.0).

## Timing & Bus Skew (0 Failing Endpoints Across All Designs)

| Design | Bitstream | Overall WNS (ns) | `clk_fpga_0` WNS (ns) | `clk_fpga_1` WNS (ns) | Overall WHS (ns) | WPWS (ns) | Bus Skew Min Slack (ns) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rprefnext` | `prefill_fifo125.bit` | `+0.025` | `+0.243` | `+0.025` | `+0.026` | `+1.870` | `+5.007` (18 paths, max `0.993` / `6.000`) |
| `rprefcompact` | `prefill8_paired125.bit` | `+0.244` | `+0.319` | `+0.244` | `+0.036` | `+1.870` | `+5.189` (18 paths, max `0.811` / `6.000`) |
| `rverify8` | `verify8_125.bit` | `+0.215` | `+0.268` | `+0.215` | `+0.031` | `+1.870` | `+5.012` (18 paths, max `0.988` / `6.000`) |
| `decode125` | `decode125.bit` | `+0.131` | `+0.131` | `+0.537` | `+0.036` | `+1.870` | — |

## Resource Utilization (`xc7z020clg400-2`)

| Design | Slice LUTs (53,200) | Slice Registers (106,400) | Block RAM Tile (140) | DSP48E1 (220) | Utilization Report |
| --- | ---: | ---: | ---: | ---: | --- |
| `rprefnext` | 34,417 (64.69%) | 40,944 (38.48%) | 140 (100.00%) | 206 (93.64%) | [utilization](rprefnext/prefill_bd_wrapper_utilization_placed.rpt) |
| `rprefcompact` | 29,410 (55.28%) | 36,412 (34.22%) | 138 (98.57%) | 206 (93.64%) | [utilization](rprefcompact/prefill_bd_wrapper_utilization_placed.rpt) |
| `rverify8` | 25,103 (47.19%) | 34,786 (32.69%) | 81 (57.86%) | 190 (86.36%) | [utilization](rverify8/prefill_bd_wrapper_utilization_placed.rpt) |
| `decode125` | 17,019 (31.99%) | 21,443 (20.15%) | 27.5 (19.64%) | 82 (37.27%) | [utilization](decode125/decode125_utilization.rpt) |
