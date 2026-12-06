#include "kernels/sm86/quantized_fixtures.h"
#include "ggml_reference_fixtures.h"

#include <array>
#include <cstdio>

using namespace inferion::kernels;

template <size_t ByteCount, size_t WeightCount>
bool check_ggml_fixture(Format format, const std::array<uint8_t, ByteCount>& bytes,
                        const std::array<float, WeightCount>& expected) {
    const QuantizedTestWeights fixture{
        format, 1, static_cast<int>(WeightCount), {bytes.begin(), bytes.end()}
    };
    const auto actual = cpu_dequantize(fixture);
    if (actual.size() != expected.size()) {
        std::printf("[%s] FAIL, decoded %zu weights, GGML expected %zu\n",
                    format_name(format), actual.size(), expected.size());
        return false;
    }

    size_t mismatches = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (actual[i] != expected[i]) {
            if (mismatches == 0) {
                std::printf("[%s] first mismatch at weight %zu, got %.9g, GGML expected %.9g\n",
                            format_name(format), i, actual[i], expected[i]);
            }
            ++mismatches;
        }
    }
    std::printf("[%s] %s, %zu/%zu weights match pinned GGML\n", format_name(format),
                mismatches == 0 ? "PASS" : "FAIL", expected.size() - mismatches, expected.size());
    return mismatches == 0;
}

int main() {
    using namespace ggml_reference;
    bool passed = true;
    passed &= check_ggml_fixture(Format::Q8_0, q8_0_bytes, q8_0_weights);
    passed &= check_ggml_fixture(Format::IQ4_XS, iq4_xs_bytes, iq4_xs_weights);
    passed &= check_ggml_fixture(Format::Q4_K, q4_K_bytes, q4_K_weights);
    passed &= check_ggml_fixture(Format::Q6_K, q6_K_bytes, q6_K_weights);
    passed &= check_ggml_fixture(Format::NVFP4_SW, nvfp4_bytes, nvfp4_weights);
    return passed ? 0 : 1;
}
