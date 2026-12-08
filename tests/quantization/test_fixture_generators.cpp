#include "kernels/sm86/quantized_fixtures.h"

#include <string>

using namespace inferion::kernels;

bool check_fixture(Format format, int rows, int cols, uint32_t seed) {
    const auto fixture = generate_quantized_weights(format, rows, cols, seed);
    const auto input = generate_fixture_input(cols);
    bool negative = false, positive = false, finite = true;
    for (half value : input) {
        const float x = INFERION_FP16_TO_FP32(value);
        negative |= x < 0.0f;
        positive |= x > 0.0f;
        finite &= std::isfinite(x) && x >= -2.0f && x <= 2.0f;
    }

    const auto weights = cpu_dequantize(fixture);
    const auto output = cpu_reference_gemv(weights, input, rows, cols);
    const auto weight_stats = reference_stats(weights);
    const auto output_stats = reference_stats(output);
    const bool deterministic = fixture.data == generate_quantized_weights(format, rows, cols, seed).data;
    const bool passed = finite && negative && positive && deterministic &&
                        weight_stats.valid() && output_stats.valid();
    printf("[%s %dx%d seed=%u] %s | weights L2=%.9g, NaN=%zu, Inf=%zu | output L2=%.9g, NaN=%zu, Inf=%zu\n",
           format_name(format), rows, cols, unsigned(seed), passed ? "PASS" : "FAIL",
           weight_stats.l2, weight_stats.nans, weight_stats.infinities,
           output_stats.l2, output_stats.nans, output_stats.infinities);
    return passed;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--write-fixtures") {
        return write_fixture_bytes(argv[2]) ? 0 : 1;
    }
    if (argc != 1) return 2;

    bool passed = check_half_conversions();
    for (auto format : quantized_formats) {
        passed &= check_fixture(format, diagnostic_size, diagnostic_size, 42);
        passed &= check_fixture(format, 257, 512, 137);
    }
    return passed ? 0 : 1;
}
