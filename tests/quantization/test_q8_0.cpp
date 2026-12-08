// Q8_0 dequantization and CPU GEMV with exactly representable hand-checked results.
#include "kernels/sm86/quantized_fixtures.h"

using namespace inferion::kernels;

int main() {
    constexpr int rows = 2, cols = QK8_0;
    const block_q8_0 blocks[rows] = {
        {half(__half_raw{0x3800}), {4, -6, 1}},
        {half(__half_raw{0x4000}), {-3, 2, -1}},
    };

    QuantizedTestWeights fixture{Format::Q8_0, rows, cols, std::vector<uint8_t>(sizeof(blocks))};
    std::memcpy(fixture.data.data(), blocks, sizeof(blocks));
    const auto weights = cpu_dequantize(fixture);

    std::vector<float> expected(rows * cols, 0.0f);
    expected[0] = 2.0f;
    expected[1] = -3.0f;
    expected[2] = 0.5f;
    expected[cols] = -6.0f;
    expected[cols + 1] = 4.0f;
    expected[cols + 2] = -2.0f;

    std::vector<half> input(cols, __float2half_rn(0.0f));
    input[0] = __float2half_rn(1.0f);
    input[1] = __float2half_rn(-2.0f);
    input[2] = __float2half_rn(0.5f);
    const auto result = cpu_reference_gemv(weights, input, rows, cols);
    const bool passed = weights == expected && result == std::vector<double>{8.25, -15.0};
    printf("Q8_0 CPU dequantization and GEMV: %s\n", passed ? "PASS" : "FAIL");
    return passed ? 0 : 1;
}
