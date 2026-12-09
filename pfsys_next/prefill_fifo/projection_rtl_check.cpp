#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

#include <ap_int.h>

using WeightBeat = ap_uint<128>;

int prefill_projection(const uint64_t*, const float*, const WeightBeat*, const WeightBeat*,
                       const WeightBeat*,
                       float*, int, int, int, volatile bool&);

static std::vector<WeightBeat> pack_exponents(const std::vector<uint8_t>& input) {
    std::vector<WeightBeat> packed(21504);
    for (size_t i = 0; i < input.size(); ++i)
        packed[i / 16] |= WeightBeat(input[i]) << ((i % 16) * 8);
    return packed;
}

static bool verify(std::ifstream& file, int offset, int matrix_rows, int width, int tokens, int rows) {
    // The real matrices share deterministic nontrivial W8A16 input, including a tail group.
    const int blocks = width / 64;
    std::vector<int8_t> weights(rows * width);
    std::vector<uint8_t> exps(344064);
    // The C/RTL wrapper copies the full AXI interface depth for each pointer.
    std::vector<WeightBeat> packed_w(1376256);
    std::vector<uint64_t> packed_x(57344);
    std::vector<int16_t> x(tokens * width);
    std::vector<float> scales(3584), result(393216);
    file.seekg(offset);
    file.read(reinterpret_cast<char*>(weights.data()), weights.size());
    file.seekg(offset + matrix_rows * width);
    file.read(reinterpret_cast<char*>(exps.data()), rows * blocks);
    if (!file) return false;
    for (size_t i = 0; i < weights.size(); ++i)
        packed_w[i / 16] |= WeightBeat(uint8_t(weights[i])) << ((i % 16) * 8);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = int16_t(int(i * 109 % 32001) - 16000);
        packed_x[i / 4] |= uint64_t(uint16_t(x[i])) << ((i % 4) * 16);
    }
    for (size_t i = 0; i < static_cast<size_t>(tokens * blocks); ++i)
        scales[i] = float(i % 11 + 1) / 190000.0f;

    const auto packed_exps = pack_exponents(exps);
    volatile bool compute_active = false;
    if (prefill_projection(packed_x.data(), scales.data(), packed_w.data(), packed_w.data(), packed_exps.data(),
                           result.data(), tokens, rows, width, compute_active) || compute_active) return false;
    for (int m = 0; m < rows; ++m) {
        for (int t = 0; t < tokens; ++t) {
            float partial[4] = {};
            for (int b = 0; b < blocks; ++b) {
                int32_t dots[4] = {};
                for (int j = 0; j < 64; ++j) {
                    int c = b * 64 + j;
                    dots[j % 4] += weights[m * width + c] * x[t * width + c];
                }
                float scale = std::ldexp(1.0f, int(exps[m * blocks + b]) - 134);
                for (int p = 0; p < 4; ++p)
                    partial[p] += (float(dots[p]) * scale) * scales[t * blocks + b];
            }
            float expected = (partial[0] + partial[2]) + (partial[1] + partial[3]);
            if (result[t * rows + m] != expected) {
                std::printf("mismatch row=%d token=%d got=%g expected=%g\n",
                            m, t, result[t * rows + m], expected);
                return false;
            }
        }
    }
    std::printf("verified %d x %d, %d tokens, %d results\n", rows, width, tokens, rows * tokens);
    return true;
}

static bool check_per_block_scaling() {
    constexpr int width = 128;
    std::vector<WeightBeat> hp0(1376256), hp2(1376256);
    const WeightBeat ones = WeightBeat(UINT64_C(0x0101010101010101)) << 64 |
                            UINT64_C(0x0101010101010101);
    for (int i = 0; i < width / 32; ++i) {
        hp0[i] = ones;
        hp2[width / 32 + i] = ones;
    }
    std::vector<uint64_t> x(57344);
    for (int i = 0; i < 16; ++i)
        x[i] = UINT64_C(0x0005000500050005);
    for (int i = 16; i < width / 4; ++i)
        x[i] = UINT64_C(0xfffbfffbfffbfffb);
    std::vector<float> xscale(3584);
    xscale[0] = 0.0625f;
    xscale[1] = 0.25f;
    std::vector<uint8_t> exps(344064);
    exps[0] = exps[1] = 134;
    std::vector<float> output(393216);
    const auto packed_exps = pack_exponents(exps);
    volatile bool compute_active = false;
    const int status = prefill_projection(x.data(), xscale.data(), hp0.data(), hp2.data(), packed_exps.data(), output.data(),
                                          1, 1, width, compute_active);
    if (status || output[0] != -60.0f) {
        std::printf("distinct xscale reproducer failed: status=%d y=%g\n", status, output[0]);
        return false;
    }
    std::puts("distinct xscale: raw block dots +320 and -320, result -60");
    return true;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s <qwen35_weights_64k.bin>\n", argv[0]);
        return 2;
    }
    const char* path = argv[1];
    std::ifstream file(path, std::ios::binary);
#ifdef QWEN_VERIFY8
    return check_per_block_scaling() && verify(file, 145109632, 3584, 1024, 4, 64) &&
           verify(file, 145109632, 3584, 1024, 8, 64) &&
           verify(file, 152564352, 1024, 3584, 7, 3) ? 0 : 1;
#elif defined(QWEN_PREFILL8_WIDE)
    return check_per_block_scaling() && verify(file, 145109632, 3584, 1024, 22, 64) &&
           verify(file, 145109632, 3584, 1024, 64, 64) &&
           verify(file, 152564352, 1024, 3584, 17, 3) ? 0 : 1;
#else
    return check_per_block_scaling() && verify(file, 145109632, 3584, 1024, 64, 64) &&
           verify(file, 152564352, 1024, 3584, 17, 3) ? 0 : 1;
#endif
}


