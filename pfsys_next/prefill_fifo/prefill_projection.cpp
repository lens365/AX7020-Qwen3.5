#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>

static constexpr int max_k = 3584;
static constexpr int max_rows = 6144;
#if defined(QWEN_VERIFY8) || defined(QWEN_PREFILL8_PAIRED)
#define QWEN_SCALE_ROW_PAIRS
#endif
#ifdef QWEN_VERIFY8
static constexpr int max_tokens = 8;
#else
static constexpr int max_tokens = 64;
#endif
#if defined(QWEN_SCALE_ROW_PAIRS) || defined(QWEN_PREFILL8_WIDE)
static constexpr int lanes = 8;
static constexpr int weights_per_cycle = 16;
static constexpr int scale_interval = 4;
#else
static constexpr int lanes = 16;
static constexpr int weights_per_cycle = 8;
static constexpr int scale_interval = 8;
#endif
static constexpr int activation_pack = weights_per_cycle / 2;
static constexpr int activation_stride = max_k / activation_pack;
static constexpr int lane_words = (max_tokens / lanes) * activation_stride;
using ActivationWord = ap_uint<16 * activation_pack>;
using ActivationBanks = ActivationWord[lanes][lane_words];

using WeightBeat = ap_uint<128>;
static constexpr int half_row_words = max_k / 32;
static constexpr int max_blocks = max_k / 64;

// A rounded integer-to-FP32 result times an exact power of two.
static float weight_scale(float dot, uint8_t e) {
    union { float f; uint32_t u; } x;
    x.f = dot;
    if (dot == 0.0f) return dot;
    const int raised = int((x.u >> 23) & 255) + int(e) - 134;
    const uint32_t sign = x.u & 0x80000000u;
    if (raised >= 255) {
        x.u = sign | 0x7f800000u;
    } else if (raised > 0) {
        x.u = (x.u & 0x807fffffu) | (uint32_t(raised) << 23);
    } else {
        // For a nonzero int32 input the subnormal shift is at most eight bits.
        const unsigned shift = 1 - raised;
        const uint32_t mant = (x.u & 0x7fffffu) | 0x800000u;
        const uint32_t tie = ((mant >> shift) & 1u);
        x.u = sign | ((mant + ((1u << (shift - 1)) - 1u) + tie) >> shift);
    }
    return x.f;
}

struct DotBlock {
    int32_t dot[lanes][4];
};

struct RawGroup {
    float sums[lanes][4];
};

static void load_activations(const uint64_t* activation_words,
                             const float* activation_scales,
                             ActivationBanks& xq,
                             float scales[max_tokens][max_blocks],
                             int tokens, int width) {
    const int blocks = width / 64;
    int activation_offset = 0;
    int scale_offset = 0;
    for (int t = 0; t < tokens; ++t, activation_offset += width / 4, scale_offset += blocks) {
        const int lane = t % lanes;
        const int base = (t / lanes) * activation_stride;
        uint64_t first_word = 0;
        for (int i = 0; i < width / 4; ++i) {
#pragma HLS PIPELINE II=1
            const uint64_t word = activation_words[activation_offset + i];
            if (activation_pack == 4) {
                xq[lane][base + i] = word;
            } else if (i & 1) {
                xq[lane][base + i / 2] = (ActivationWord(word) << 64) | first_word;
            } else {
                first_word = word;
            }
        }
        for (int b = 0; b < blocks; ++b) {
#pragma HLS PIPELINE II=1
            scales[t][b] = activation_scales[scale_offset + b];
        }
    }
}

static void load_rows(const WeightBeat* weight_hp0,
                      const WeightBeat* weight_hp2,
                      const WeightBeat* weight_exponents,
                      hls::stream<WeightBeat>& lower_stream,
                      hls::stream<WeightBeat>& upper_stream,
#ifdef QWEN_PREFILL8_PAIRED
                      hls::stream<WeightBeat>& odd_lower_stream,
                      hls::stream<WeightBeat>& odd_upper_stream,
#endif
                      hls::stream<uint8_t>& exp_stream,
#ifdef QWEN_SCALE_ROW_PAIRS
                      hls::stream<uint8_t>& odd_exp_stream,
#endif
                      int rows, int width) {
#pragma HLS INLINE off
    const int midpoint = width / 32;
    const int blocks = width / 64;
    int weight_offset = 0;
    int exponent_offset = 0;
    for (int m = 0; m < rows; ++m, weight_offset += width / 16, exponent_offset += blocks) {
        for (int i = 0; i < midpoint; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=4 max=112
            const WeightBeat lower = weight_hp0[weight_offset + i];
            const WeightBeat upper = weight_hp2[weight_offset + midpoint + i];
#ifdef QWEN_PREFILL8_PAIRED
            if (m & 1) {
                odd_lower_stream.write(lower);
                odd_upper_stream.write(upper);
            } else
#endif
            {
                lower_stream.write(lower);
                upper_stream.write(upper);
            }
        }
        const int first_word = exponent_offset >> 4;
        const int last_word = (exponent_offset + blocks - 1) >> 4;
        const int n_words = last_word - first_word + 1;
        WeightBeat exp_words[5];
        for (int w = 0; w < n_words; ++w) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=8
            exp_words[w] = weight_exponents[first_word + w];
        }
        for (int b = 0; b < blocks; ++b) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=2 max=56
            const int byte_idx = exponent_offset + b;
            const WeightBeat wd = exp_words[(byte_idx >> 4) - first_word];
            const uint8_t exponent = uint8_t(wd >> ((byte_idx & 15) * 8));
#ifdef QWEN_SCALE_ROW_PAIRS
            if (m & 1) odd_exp_stream.write(exponent);
            else
#endif
                exp_stream.write(exponent);
        }
    }
}

static void dot_rows(hls::stream<WeightBeat>& lower_stream,
                     hls::stream<WeightBeat>& upper_stream,
#ifdef QWEN_PREFILL8_PAIRED
                     hls::stream<WeightBeat>& odd_lower_stream,
                     hls::stream<WeightBeat>& odd_upper_stream,
#endif
                     const ActivationBanks& xq,
                     hls::stream<DotBlock>& dots_stream,
#ifdef QWEN_SCALE_ROW_PAIRS
                     hls::stream<DotBlock>& odd_dots_stream,
#endif
                     int tokens, int rows, int width, volatile bool& compute_active) {
#pragma HLS INLINE off
#ifdef QWEN_PREFILL8_PAIRED
    // The two rows alternate on one port, so their beats share the same RAM.
    WeightBeat row_pair[4 * half_row_words];
#pragma HLS BIND_STORAGE variable=row_pair type=ram_2p impl=bram
    int32_t accum[2][lanes][4];
#pragma HLS ARRAY_PARTITION variable=accum complete dim=0
#else
    WeightBeat lower[half_row_words];
    WeightBeat upper[half_row_words];
#pragma HLS BIND_STORAGE variable=lower type=ram_1p impl=bram
#pragma HLS BIND_STORAGE variable=upper type=ram_1p impl=bram

    int32_t partial[lanes][4];
#pragma HLS ARRAY_PARTITION variable=partial complete dim=0
#endif

    const int midpoint = width / 32;
    const int groups = (tokens + lanes - 1) / lanes;
    const int steps_per_group = width / weights_per_cycle;
    const int steps_per_block = 64 / weights_per_cycle;

    compute_active = true;
#ifdef QWEN_PREFILL8_PAIRED
    for (int m = 0; m < rows; m += 2) {
        const bool pair = m + 1 < rows;
#else
    for (int m = 0; m < rows; ++m) {
#endif
        for (int g = 0; g < groups; ++g) {
            const int first = g * lanes;
            const int base = g * activation_stride;
#ifdef QWEN_PREFILL8_PAIRED
            for (int step = 0; step < 2 * steps_per_group; ++step) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=4 max=448
#pragma HLS DEPENDENCE variable=accum type=inter direction=RAW distance=2 true
                const int odd = step & 1;
                if (odd && !pair) continue;
                const int i = step / 2;
                const ap_uint<9> addr = step;
                WeightBeat weights;
                if (g == 0) {
                    if (i < midpoint) {
                        weights = odd ? odd_lower_stream.read() : lower_stream.read();
                    } else {
                        weights = odd ? odd_upper_stream.read() : upper_stream.read();
                    }
                    row_pair[addr] = weights;
                } else {
                    weights = row_pair[addr];
                }
#else
            for (int i = 0; i < steps_per_group; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=16 max=448
                const int word = i / (16 / weights_per_cycle);
                const bool first_beat = i % (16 / weights_per_cycle) == 0;
                WeightBeat beat;
                if (g == 0) {
                    if (first_beat) {
                        if (word < midpoint) {
                            beat = lower_stream.read();
                            lower[word] = beat;
                        } else {
                            beat = upper_stream.read();
                            upper[word - midpoint] = beat;
                        }
                    } else {
                        beat = word < midpoint ? lower[word] : upper[word - midpoint];
                    }
                } else {
                    beat = word < midpoint ? lower[word] : upper[word - midpoint];
                }
                const WeightBeat weights = first_beat ? beat : beat >> 64;
#endif
                const bool start_block = i % steps_per_block == 0;
                const bool end_block = i % steps_per_block == steps_per_block - 1;
                DotBlock block;
                for (int lane = 0; lane < lanes; ++lane) {
#pragma HLS UNROLL
                    const bool valid = first + lane < tokens;
                    const ActivationWord low = valid ? xq[lane][base + 2 * i] : ActivationWord(0);
                    const ActivationWord high = valid ? xq[lane][base + 2 * i + 1] : ActivationWord(0);
                    for (int p = 0; p < 4; ++p) {
#pragma HLS UNROLL
#ifdef QWEN_PREFILL8_PAIRED
                        int32_t dot = start_block ? 0 : accum[odd][lane][p];
#else
                        int32_t dot = start_block ? 0 : partial[lane][p];
#endif
                        for (int j = p; j < activation_pack; j += 4) {
#pragma HLS UNROLL
                            const int16_t lo = int16_t(low >> (16 * j));
                            const int16_t hi = int16_t(high >> (16 * j));
                            const int8_t wl = int8_t(weights >> (j * 8));
                            const int8_t wh = int8_t(weights >> ((j + activation_pack) * 8));
                            dot += wl * lo + wh * hi;
                        }
                        block.dot[lane][p] = dot;
#ifdef QWEN_PREFILL8_PAIRED
                        accum[odd][lane][p] = dot;
#else
                        partial[lane][p] = dot;
#endif
                    }
                }
                if (end_block) {
#ifdef QWEN_PREFILL8_PAIRED
                    if (odd) odd_dots_stream.write(block);
                    else
#elif defined(QWEN_VERIFY8)
                    if (m & 1) odd_dots_stream.write(block);
                    else
#endif
                        dots_stream.write(block);
                }
            }
        }
    }
    compute_active = false;
}

#ifdef QWEN_SCALE_ROW_PAIRS
static void scale_rows(hls::stream<DotBlock>& dots_stream,
                       hls::stream<DotBlock>& odd_dots_stream,
                       hls::stream<uint8_t>& exp_stream,
                       hls::stream<uint8_t>& odd_exp_stream,
                       const float scales[max_tokens][max_blocks],
                       hls::stream<RawGroup>& raw_group_stream,
                       int tokens, int rows, int width) {
#pragma HLS INLINE off
    uint32_t previous[2][lanes][4];
#pragma HLS ARRAY_PARTITION variable=previous complete dim=0
    const int blocks = width / 64;
#ifdef QWEN_PREFILL8_PAIRED
    uint8_t exps[2][max_blocks];
#pragma HLS ARRAY_PARTITION variable=exps complete dim=1
    const int groups = (tokens + lanes - 1) / lanes;
#endif
    for (int m = 0; m < rows; m += 2) {
#ifdef QWEN_PREFILL8_PAIRED
        for (int g = 0; g < groups; ++g) {
            const int first = g * lanes;
#else
        const int first = 0;
#endif
        for (int step = 0; step < 2 * blocks; ++step) {
#pragma HLS PIPELINE II=4
#pragma HLS DEPENDENCE variable=previous type=inter direction=RAW distance=2 true
#pragma HLS LOOP_TRIPCOUNT min=2 max=112
            const bool odd = step & 1;
            const bool present = !odd || m + 1 < rows;
            const int block_index = step / 2;
            DotBlock block = {};
            uint8_t exponent = 134;
            if (present && odd) {
                block = odd_dots_stream.read();
            } else if (present) {
                block = dots_stream.read();
            }
            if (present) {
#ifdef QWEN_PREFILL8_PAIRED
                exponent = g == 0 ? (odd ? odd_exp_stream.read() : exp_stream.read()) : exps[odd][block_index];
                if (g == 0) exps[odd][block_index] = exponent;
#else
                exponent = odd ? odd_exp_stream.read() : exp_stream.read();
#endif
            }
            RawGroup group;
            for (int lane = 0; lane < lanes; ++lane) {
#pragma HLS UNROLL
                const float activation_scale = first + lane < tokens ? scales[first + lane][block_index] : 0.0f;
                for (int p = 0; p < 4; ++p) {
#pragma HLS UNROLL
                    // Each row revisits the adder after two iterations.
                    union { float f; uint32_t u; } prior, next;
                    prior.u = block_index == 0 ? 0u : previous[odd][lane][p];
                    const float weighted = weight_scale(float(block.dot[lane][p]), exponent);
                    const float updated = prior.f + weighted * activation_scale;
#pragma HLS BIND_OP variable=updated op=fadd impl=fulldsp latency=8
                    next.f = updated;
                    previous[odd][lane][p] = next.u;
                    group.sums[lane][p] = updated;
                }
            }
            if (present && block_index == blocks - 1) raw_group_stream.write(group);
        }
#ifdef QWEN_PREFILL8_PAIRED
        }
#endif
    }
}
#else
static void scale_rows(hls::stream<DotBlock>& dots_stream,
                       hls::stream<uint8_t>& exp_stream,
                       const float scales[max_tokens][max_blocks],
                       hls::stream<RawGroup>& raw_group_stream,
                       int tokens, int rows, int width) {
#pragma HLS INLINE off
    uint8_t exps[max_blocks];
    float sums[lanes][4];
#pragma HLS ARRAY_PARTITION variable=sums complete dim=0

    const int blocks = width / 64;
    const int groups = (tokens + lanes - 1) / lanes;

    for (int m = 0; m < rows; ++m) {
        for (int g = 0; g < groups; ++g) {
            const int first = g * lanes;
            for (int b = 0; b < blocks; ++b) {
#pragma HLS PIPELINE II=scale_interval
#pragma HLS LOOP_TRIPCOUNT min=2 max=56
                const DotBlock block = dots_stream.read();
                const uint8_t exp_val = (g == 0) ? exp_stream.read() : exps[b];
                if (g == 0) exps[b] = exp_val;
                RawGroup rg;
                for (int lane = 0; lane < lanes; ++lane) {
#pragma HLS UNROLL
                    if (first + lane < tokens) {
                        const float activation_scale = scales[first + lane][b];
                        for (int p = 0; p < 4; ++p) {
#pragma HLS UNROLL
                            const float prev = (b == 0) ? 0.0f : sums[lane][p];
                            const float weighted = weight_scale(float(block.dot[lane][p]), exp_val);
                            const float updated = prev + weighted * activation_scale;
#ifdef QWEN_PREFILL8_WIDE
#pragma HLS BIND_OP variable=updated op=fadd impl=fabric latency=4
#else
#pragma HLS BIND_OP variable=updated op=fadd impl=fulldsp latency=scale_interval
#endif
                            sums[lane][p] = updated;
                            rg.sums[lane][p] = updated;
                        }
                    } else {
                        for (int p = 0; p < 4; ++p) {
#pragma HLS UNROLL
                            rg.sums[lane][p] = 0.0f;
                        }
                    }
                }
                if (b == blocks - 1) raw_group_stream.write(rg);
            }
        }
    }
}
#endif

static constexpr int out_tile_rows = 8;

static void assemble_tiles(hls::stream<RawGroup>& raw_group_stream,
                           hls::stream<float>& tiles, int tokens, int rows) {
#pragma HLS INLINE off
    const int groups = (tokens + lanes - 1) / lanes;
    for (int first_row = 0; first_row < rows; first_row += out_tile_rows) {
        const int count = rows - first_row < out_tile_rows ? rows - first_row : out_tile_rows;
        float tile[max_tokens][out_tile_rows];
#pragma HLS BIND_STORAGE variable=tile type=ram_1p impl=bram
#ifdef QWEN_PREFILL8_PAIRED
        for (int i_row = 0; i_row < count; i_row += 2) {
#else
        for (int i_row = 0; i_row < count; ++i_row) {
#endif
            for (int g = 0; g < groups; ++g) {
                const int first_token = g * lanes;
#ifdef QWEN_PREFILL8_PAIRED
                for (int row = i_row; row < i_row + 2 && row < count; ++row) {
#else
                const int row = i_row;
#endif
                const RawGroup rg = raw_group_stream.read();
                for (int lane = 0; lane < lanes; ++lane) {
#pragma HLS PIPELINE II=1
                    if (first_token + lane < tokens)
                        tile[first_token + lane][row] =
                            (rg.sums[lane][0] + rg.sums[lane][2]) +
                            (rg.sums[lane][1] + rg.sums[lane][3]);
                }
#ifdef QWEN_PREFILL8_PAIRED
                }
#endif
            }
        }
        for (int t = 0; t < tokens; ++t) {
            for (int i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
                tiles.write(tile[t][i]);
            }
        }
    }
}

static void write_tiles(hls::stream<float>& tiles,
                        float* result, int tokens, int rows) {
#pragma HLS INLINE off
    for (int first_row = 0; first_row < rows; first_row += out_tile_rows) {
        const int count = rows - first_row < out_tile_rows ? rows - first_row : out_tile_rows;
        for (int t = 0; t < tokens; ++t) {
            const int base = t * rows + first_row;
            for (int i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
                result[base + i] = tiles.read();
            }
        }
    }
}

static void process_rows(const ActivationBanks& xq,
                         const float scales[max_tokens][max_blocks],
                         const WeightBeat* weight_hp0,
                         const WeightBeat* weight_hp2,
                         const WeightBeat* weight_exponents,
                         float* result,
                         int tokens, int rows, int width, volatile bool& compute_active) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
#pragma HLS STABLE variable=xq
#pragma HLS STABLE variable=scales

    hls::stream<WeightBeat> lower_stream("lower_stream");
    hls::stream<WeightBeat> upper_stream("upper_stream");
    hls::stream<uint8_t> exp_stream("exp_stream");
    hls::stream<DotBlock> dots_stream("dots_stream");
    hls::stream<RawGroup> raw_group_stream("raw_group_stream");
#pragma HLS STREAM variable=lower_stream depth=128 type=fifo
#pragma HLS BIND_STORAGE variable=lower_stream type=fifo impl=bram
#pragma HLS STREAM variable=upper_stream depth=128 type=fifo
#pragma HLS BIND_STORAGE variable=upper_stream type=fifo impl=bram
#pragma HLS STREAM variable=exp_stream depth=128 type=fifo
#pragma HLS BIND_STORAGE variable=exp_stream type=fifo impl=srl
#pragma HLS STREAM variable=raw_group_stream depth=4 type=fifo
#pragma HLS BIND_STORAGE variable=raw_group_stream type=fifo impl=srl

#ifdef QWEN_SCALE_ROW_PAIRS
    hls::stream<DotBlock> odd_dots_stream("odd_dots_stream");
    hls::stream<uint8_t> odd_exp_stream("odd_exp_stream");
#ifdef QWEN_PREFILL8_PAIRED
    // The producer alternates rows within a block, so each FIFO only needs to absorb jitter.
#pragma HLS STREAM variable=dots_stream depth=8 type=fifo
#pragma HLS BIND_STORAGE variable=dots_stream type=fifo impl=srl
#pragma HLS STREAM variable=odd_dots_stream depth=8 type=fifo
#pragma HLS BIND_STORAGE variable=odd_dots_stream type=fifo impl=srl
#else
    // The verifier produces a whole row before switching to the next row.
#pragma HLS STREAM variable=dots_stream depth=56 type=fifo
#pragma HLS BIND_STORAGE variable=dots_stream type=fifo impl=bram
#pragma HLS STREAM variable=odd_dots_stream depth=56 type=fifo
#pragma HLS BIND_STORAGE variable=odd_dots_stream type=fifo impl=bram
#endif
#pragma HLS STREAM variable=odd_exp_stream depth=128 type=fifo
#pragma HLS BIND_STORAGE variable=odd_exp_stream type=fifo impl=srl
#ifdef QWEN_PREFILL8_PAIRED
    hls::stream<WeightBeat> odd_lower_stream("odd_lower_stream"), odd_upper_stream("odd_upper_stream");
#pragma HLS STREAM variable=odd_lower_stream depth=128 type=fifo
#pragma HLS BIND_STORAGE variable=odd_lower_stream type=fifo impl=bram
#pragma HLS STREAM variable=odd_upper_stream depth=128 type=fifo
#pragma HLS BIND_STORAGE variable=odd_upper_stream type=fifo impl=bram
    load_rows(weight_hp0, weight_hp2, weight_exponents, lower_stream, upper_stream,
              odd_lower_stream, odd_upper_stream, exp_stream, odd_exp_stream, rows, width);
    dot_rows(lower_stream, upper_stream, odd_lower_stream, odd_upper_stream, xq, dots_stream, odd_dots_stream,
             tokens, rows, width, compute_active);
#else
    load_rows(weight_hp0, weight_hp2, weight_exponents,
              lower_stream, upper_stream, exp_stream, odd_exp_stream, rows, width);
    dot_rows(lower_stream, upper_stream, xq, dots_stream, odd_dots_stream,
             tokens, rows, width, compute_active);
#endif
    scale_rows(dots_stream, odd_dots_stream, exp_stream, odd_exp_stream, scales,
               raw_group_stream, tokens, rows, width);
#else
#pragma HLS STREAM variable=dots_stream depth=8 type=fifo
#pragma HLS BIND_STORAGE variable=dots_stream type=fifo impl=srl
    load_rows(weight_hp0, weight_hp2, weight_exponents,
              lower_stream, upper_stream, exp_stream, rows, width);
    dot_rows(lower_stream, upper_stream, xq, dots_stream, tokens, rows, width, compute_active);
    scale_rows(dots_stream, exp_stream, scales, raw_group_stream, tokens, rows, width);
#endif
    hls::stream<float> tiles;
#pragma HLS STREAM variable=tiles depth=512
#pragma HLS BIND_STORAGE variable=tiles type=fifo impl=bram
    assemble_tiles(raw_group_stream, tiles, tokens, rows);
    write_tiles(tiles, result, tokens, rows);
}

// Xq[T,K], Xscale[T,K/64], Wq[M,K], Wexp[M,K/64] -> Y[T,M].
// Each row's weights and burst-packed exponents are prefetched while previous rows
// execute continuously across all 16-token groups.
int prefill_projection(const uint64_t* activation_words, const float* activation_scales,
                       const WeightBeat* weight_hp0, const WeightBeat* weight_hp2,
                       const WeightBeat* weight_exponents,
                       float* result, int tokens, int rows, int width, volatile bool& compute_active) {
#pragma HLS INTERFACE m_axi port=activation_words bundle=inputs depth=57344
#pragma HLS INTERFACE m_axi port=activation_scales bundle=inputs depth=3584
#pragma HLS INTERFACE m_axi port=weight_exponents bundle=weights0 depth=21504 max_read_burst_length=16 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=weight_hp0 bundle=weights0 depth=1376256 max_read_burst_length=16 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=weight_hp2 bundle=weights2 depth=1376256 max_read_burst_length=16 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=result bundle=outputs depth=393216 max_write_burst_length=16 num_write_outstanding=8
#pragma HLS INTERFACE s_axilite port=activation_words bundle=control
#pragma HLS INTERFACE s_axilite port=activation_scales bundle=control
#pragma HLS INTERFACE s_axilite port=weight_hp0 bundle=control
#pragma HLS INTERFACE s_axilite port=weight_hp2 bundle=control
#pragma HLS INTERFACE s_axilite port=weight_exponents bundle=control
#pragma HLS INTERFACE s_axilite port=result bundle=control
#pragma HLS INTERFACE s_axilite port=tokens bundle=control
#pragma HLS INTERFACE s_axilite port=rows bundle=control
#pragma HLS INTERFACE s_axilite port=width bundle=control
#pragma HLS INTERFACE ap_vld port=compute_active
#pragma HLS INTERFACE s_axilite port=return bundle=control
    if (tokens < 1 || tokens > max_tokens || rows < 1 || rows > max_rows ||
        width < 64 || width > max_k || width % 64 != 0)
        return -1;

    ActivationBanks xq;
    float scales[max_tokens][max_blocks];
#pragma HLS ARRAY_PARTITION variable=xq complete dim=1
#pragma HLS ARRAY_PARTITION variable=scales cyclic factor=lanes dim=1
#pragma HLS BIND_STORAGE variable=xq type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=scales type=ram_1p impl=lutram

    load_activations(activation_words, activation_scales, xq, scales, tokens, width);
    process_rows(xq, scales, weight_hp0, weight_hp2, weight_exponents,
                 result, tokens, rows, width, compute_active);
    return 0;
}
