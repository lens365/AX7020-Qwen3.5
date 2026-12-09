#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>

static constexpr int max_k = 3584;
static constexpr int max_rows = 6144;
static constexpr int max_blocks = max_k / 64;

using WeightBeat = ap_uint<128>;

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

struct RowBlockDot {
    int32_t dot0[4];
    int32_t dot1[4];
    bool has_row1;
};

static void load_act_vec(const uint64_t* activation_words,
                         const float* activation_scales,
                         uint64_t xq_lo[max_k / 8],
                         uint64_t xq_hi[max_k / 8],
                         float scales[max_blocks],
                         int width) {
    const int blocks = width / 64;
    const int pairs = width / 8;
    for (int i = 0; i < pairs; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=8 max=448
        xq_lo[i] = activation_words[2 * i];
        xq_hi[i] = activation_words[2 * i + 1];
    }
    for (int b = 0; b < blocks; ++b) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=56
        scales[b] = activation_scales[b];
    }
}

// A complete contiguous half of W[M,K] is fetched as one AXI stream.
template<int port>
static void fetch_half(const WeightBeat* source, int offset, int length,
                       hls::stream<WeightBeat>& words) {
#pragma HLS INLINE off
    for (int i = 0; i < length; ++i) {
#pragma HLS PIPELINE II=1
        words.write(source[offset + i]);
    }
}

struct ExpPair { uint8_t first, second; };

static void fetch_exponents(const WeightBeat* source, hls::stream<ExpPair>& exps,
                            int rows, int blocks) {
#pragma HLS INLINE off
    const int top_rows = (rows + 1) / 2;
    for (int m = 0; m < top_rows; ++m) {
        const int start0 = m * blocks;
        const int start1 = (top_rows + m) * blocks;
        WeightBeat word0 = 0, word1 = 0;
        for (int b = 0; b < blocks; ++b) {
#pragma HLS PIPELINE II=1
            const int idx0 = start0 + b;
            const int idx1 = start1 + b;
            if (!b || !(idx0 & 15)) word0 = source[idx0 >> 4] >> (8 * (idx0 & 15));
            if (m < rows / 2 && (!b || !(idx1 & 15)))
                word1 = source[idx1 >> 4] >> (8 * (idx1 & 15));
            exps.write({uint8_t(word0), uint8_t(word1)});
            word0 >>= 8;
            word1 >>= 8;
        }
    }
}

static void stream_dual_dots(hls::stream<WeightBeat>& hp0_words,
                             hls::stream<WeightBeat>& hp2_words,
                             const uint64_t xq_lo[max_k / 8],
                             const uint64_t xq_hi[max_k / 8],
                             hls::stream<RowBlockDot>& dots_stream,
                             int rows, int width, volatile bool& compute_active) {
#pragma HLS INLINE off
    const int half_rows = rows / 2;
    const int rem_rows = rows & 1;
    const int top_rows = half_rows + rem_rows;
    const int beats_per_row = width / 16;

    int32_t acc0[4];
    int32_t acc1[4];
#pragma HLS ARRAY_PARTITION variable=acc0 complete dim=0
#pragma HLS ARRAY_PARTITION variable=acc1 complete dim=0

    compute_active = true;
    for (int m = 0; m < top_rows; ++m) {
        const bool has_row1 = (m < half_rows);
        for (int s = 0; s < beats_per_row; ++s) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=4 max=224
            const WeightBeat w0 = hp0_words.read();
            const WeightBeat w1 = has_row1 ? hp2_words.read() : WeightBeat(0);

            const uint64_t x0 = xq_lo[2 * s];
            const uint64_t x1 = xq_hi[2 * s];
            const uint64_t x2 = xq_lo[2 * s + 1];
            const uint64_t x3 = xq_hi[2 * s + 1];

            const bool blk_start = (s & 3) == 0;
            const bool blk_end = (s & 3) == 3;
            RowBlockDot out_blk;
            out_blk.has_row1 = has_row1;

            for (int p = 0; p < 4; ++p) {
#pragma HLS UNROLL
                const int16_t a0 = int16_t(x0 >> (16 * p));
                const int16_t a1 = int16_t(x1 >> (16 * p));
                const int16_t a2 = int16_t(x2 >> (16 * p));
                const int16_t a3 = int16_t(x3 >> (16 * p));

                const int8_t m00 = int8_t(w0 >> (8 * p));
                const int8_t m01 = int8_t(w0 >> (8 * (p + 4)));
                const int8_t m02 = int8_t(w0 >> (8 * (p + 8)));
                const int8_t m03 = int8_t(w0 >> (8 * (p + 12)));

                const int8_t m10 = int8_t(w1 >> (8 * p));
                const int8_t m11 = int8_t(w1 >> (8 * (p + 4)));
                const int8_t m12 = int8_t(w1 >> (8 * (p + 8)));
                const int8_t m13 = int8_t(w1 >> (8 * (p + 12)));

                const int32_t d0 = (blk_start ? 0 : acc0[p]) +
                                   m00 * a0 + m01 * a1 + m02 * a2 + m03 * a3;
                const int32_t d1 = (blk_start ? 0 : acc1[p]) +
                                   m10 * a0 + m11 * a1 + m12 * a2 + m13 * a3;
                acc0[p] = d0;
                acc1[p] = d1;
                out_blk.dot0[p] = d0;
                out_blk.dot1[p] = d1;
            }
            if (blk_end) dots_stream.write(out_blk);
        }
    }
    compute_active = false;
}

struct ScaledBlockInput {
    RowBlockDot dot;
    ExpPair e;
    float scale;
};

struct PairOutput { float first, second; };

// Alternate output pairs between two FP32 accumulators. Each accumulator
// preserves its row's block order while the other handles the next pair.
static void distribute(hls::stream<RowBlockDot>& dots, hls::stream<ExpPair>& exps,
                       const float scales[max_blocks], hls::stream<ScaledBlockInput>& first,
                       hls::stream<ScaledBlockInput>& second,
                       int pairs, int blocks) {
#pragma HLS INLINE off
    for (int m = 0; m < pairs; ++m) {
        for (int b = 0; b < blocks; ++b) {
#pragma HLS PIPELINE II=1
            const ScaledBlockInput block = {dots.read(), exps.read(), scales[b]};
            if (m & 1) second.write(block);
            else first.write(block);
        }
    }
}

template<int consumer>
static void scale_pairs(hls::stream<ScaledBlockInput>& blocks_in,
                        hls::stream<PairOutput>& out,
                        int count, int blocks) {
#pragma HLS INLINE off
    float sums0[4], sums1[4];
#pragma HLS ARRAY_PARTITION variable=sums0 complete
#pragma HLS ARRAY_PARTITION variable=sums1 complete
    for (int m = 0; m < count; ++m) {
        for (int p = 0; p < 4; ++p) {
#pragma HLS UNROLL
            sums0[p] = 0.0f;
            sums1[p] = 0.0f;
        }
        for (int b = 0; b < blocks; ++b) {
#pragma HLS PIPELINE II=8
            const ScaledBlockInput in = blocks_in.read();
            const float scale = in.scale;
            for (int p = 0; p < 4; ++p) {
#pragma HLS UNROLL
                const float u0 = sums0[p] + weight_scale(float(in.dot.dot0[p]), in.e.first) * scale;
                const float u1 = sums1[p] + weight_scale(float(in.dot.dot1[p]), in.e.second) * scale;
#pragma HLS BIND_OP variable=u0 op=fadd impl=fulldsp latency=8
#pragma HLS BIND_OP variable=u1 op=fadd impl=fulldsp latency=8
                sums0[p] = u0;
                sums1[p] = u1;
            }
        }
        out.write({(sums0[0] + sums0[2]) + (sums0[1] + sums0[3]),
                   (sums1[0] + sums1[2]) + (sums1[1] + sums1[3])});
    }
}

static void store_pairs(hls::stream<PairOutput>& first, hls::stream<PairOutput>& second,
                        float* result, int rows) {
#pragma HLS INLINE off
    const int half = rows / 2;
    const int top = (rows + 1) / 2;
    float tail[max_rows / 2];
#pragma HLS BIND_STORAGE variable=tail type=ram_1p impl=bram
    for (int m = 0; m < top; ++m) {
#pragma HLS PIPELINE II=1
        const PairOutput v = m & 1 ? second.read() : first.read();
        result[m] = v.first;
        if (m < half) tail[m] = v.second;
    }
    for (int m = 0; m < half; ++m) {
#pragma HLS PIPELINE II=1
        result[top + m] = tail[m];
    }
}

static void run_decode_rows(const WeightBeat* weight_hp0,
                            const WeightBeat* weight_hp2,
                            const WeightBeat* weight_exponents,
                            const uint64_t xq_lo[max_k / 8],
                            const uint64_t xq_hi[max_k / 8],
                            const float scales[max_blocks],
                            float* result,
                            int rows, int width, volatile bool& compute_active) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
#pragma HLS STABLE variable=xq_lo
#pragma HLS STABLE variable=xq_hi
#pragma HLS STABLE variable=scales

    hls::stream<RowBlockDot> dots_stream("dots_stream");
#pragma HLS STREAM variable=dots_stream depth=8 type=fifo
#pragma HLS BIND_STORAGE variable=dots_stream type=fifo impl=srl

    hls::stream<WeightBeat> hp0_words, hp2_words;
    hls::stream<ExpPair> exps;
#pragma HLS STREAM variable=hp0_words depth=64
#pragma HLS STREAM variable=hp2_words depth=64
#pragma HLS STREAM variable=exps depth=64
#pragma HLS BIND_STORAGE variable=hp0_words type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=hp2_words type=fifo impl=bram
    const int split = ((rows + 1) / 2) * (width / 16);
    const int tail = (rows / 2) * (width / 16);
    fetch_half<0>(weight_hp0, 0, split, hp0_words);
    fetch_half<2>(weight_hp2, split, tail, hp2_words);
    fetch_exponents(weight_exponents, exps, rows, width / 64);
    stream_dual_dots(hp0_words, hp2_words, xq_lo, xq_hi, dots_stream, rows, width, compute_active);
    hls::stream<ScaledBlockInput> first_blocks, second_blocks;
    hls::stream<PairOutput> first_results, second_results;
#pragma HLS STREAM variable=first_blocks depth=64
#pragma HLS STREAM variable=second_blocks depth=64
#pragma HLS STREAM variable=first_results depth=4
#pragma HLS STREAM variable=second_results depth=4
#pragma HLS BIND_STORAGE variable=first_blocks type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=second_blocks type=fifo impl=bram
    const int pairs = (rows + 1) / 2;
    const int blocks = width / 64;
    distribute(dots_stream, exps, scales, first_blocks, second_blocks, pairs, blocks);
    scale_pairs<0>(first_blocks, first_results, (pairs + 1) / 2, blocks);
    scale_pairs<1>(second_blocks, second_results, pairs / 2, blocks);
    store_pairs(first_results, second_results, result, rows);
}

// Single-token (T=1) row-parallel BFP8 GEMV: splits rows across HP0 (top half)
// and HP2 (bottom half), streaming 32 INT8 weights/cycle while sharing one xq[K].
int decode_gemv(const uint64_t* activation_words,
                const float* activation_scales,
                const WeightBeat* weight_hp0,
                const WeightBeat* weight_hp2,
                const WeightBeat* weight_exponents,
                float* result,
                int tokens, int rows, int width, volatile bool& compute_active) {
#pragma HLS INTERFACE m_axi port=activation_words bundle=inputs depth=896
#pragma HLS INTERFACE m_axi port=activation_scales bundle=inputs depth=56
#pragma HLS INTERFACE m_axi port=weight_exponents bundle=inputs depth=21504 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=weight_hp0 bundle=weights0 depth=1376256 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=weight_hp2 bundle=weights2 depth=1376256 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=result bundle=outputs depth=6144 max_write_burst_length=64 num_write_outstanding=4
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
    if (tokens != 1 || rows < 1 || rows > max_rows || width < 64 || width > max_k || width % 64 != 0)
        return -1;

    uint64_t xq_lo[max_k / 8];
    uint64_t xq_hi[max_k / 8];
    float scales[max_blocks];
#pragma HLS BIND_STORAGE variable=xq_lo type=ram_1p impl=bram
#pragma HLS BIND_STORAGE variable=xq_hi type=ram_1p impl=bram
#pragma HLS BIND_STORAGE variable=scales type=ram_1p impl=lutram

    load_act_vec(activation_words, activation_scales, xq_lo, xq_hi, scales, width);
    run_decode_rows(weight_hp0, weight_hp2, weight_exponents, xq_lo, xq_hi, scales, result, rows, width, compute_active);
    return 0;
}
