#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>
#include <ap_int.h>

using WeightBeat = ap_uint<128>;

int decode_gemv(const uint64_t*, const float*, const WeightBeat*, const WeightBeat*,
                const WeightBeat*, float*, int, int, int, volatile bool&);

static bool verify(std::ifstream& file, int offset, int matrix_rows, int width, int rows) {
    const int blocks = width / 64;
    std::vector<int8_t> weights(rows * width);
    std::vector<uint8_t> exps(344064);
    std::vector<WeightBeat> packed_w(1376256);
    std::vector<uint64_t> packed_x(896);
    std::vector<int16_t> x(width);
    std::vector<float> scales(56), result(6144);
    file.seekg(offset);
    file.read(reinterpret_cast<char*>(weights.data()), weights.size());
    file.seekg(offset + matrix_rows * width);
    file.read(reinterpret_cast<char*>(exps.data()), rows * blocks);
    if (!file) return false;
    for (size_t i = 0; i < weights.size(); ++i)
        packed_w[i / 16] |= WeightBeat(uint8_t(weights[i])) << ((i % 16) * 8);
    for (int i = 0; i < width; ++i) {
        x[i] = int16_t(int(i * 109 % 32001) - 16000);
        packed_x[i / 4] |= uint64_t(uint16_t(x[i])) << ((i % 4) * 16);
    }
    for (int i = 0; i < blocks; ++i)
        scales[i] = float(i % 11 + 1) / 190000.0f;

    std::vector<WeightBeat> packed_exps(21504);
    for (size_t i = 0; i < exps.size(); ++i)
        packed_exps[i / 16] |= WeightBeat(exps[i]) << ((i % 16) * 8);
    volatile bool compute_active = false;
    if (decode_gemv(packed_x.data(), scales.data(), packed_w.data(), packed_w.data(),
                    packed_exps.data(), result.data(), 1, rows, width, compute_active))
        return false;

    for (int m = 0; m < rows; ++m) {
        float partial[4] = {};
        for (int b = 0; b < blocks; ++b) {
            int32_t dots[4] = {};
            for (int j = 0; j < 64; ++j) {
                int c = b * 64 + j;
                dots[j % 4] += weights[m * width + c] * x[c];
            }
            float scale = std::ldexp(1.0f, int(exps[m * blocks + b]) - 134);
            for (int p = 0; p < 4; ++p)
                partial[p] += (float(dots[p]) * scale) * scales[b];
        }
        float expected = (partial[0] + partial[2]) + (partial[1] + partial[3]);
        if (result[m] != expected) {
            std::printf("mismatch row=%d got=%g expected=%g\n", m, result[m], expected);
            return false;
        }
    }
    std::printf("verified decode %d x %d (%d results)\n", rows, width, rows);
    return true;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s <qwen35_weights_64k.bin>\n", argv[0]);
        return 2;
    }
    const char* path = argv[1];
    std::ifstream file(path, std::ios::binary);
    return verify(file, 145109632, 3584, 1024, 64) &&
           verify(file, 152564352, 1024, 3584, 3) ? 0 : 1;
}
