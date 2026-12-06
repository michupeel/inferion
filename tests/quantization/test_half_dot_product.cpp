#include "inferion/kernels/half_dot_product.h"
#include "inferion/kernels/model_workloads.h"

using namespace inferion::kernels;

int main() {
    const std::vector<double> large = {1024.25, -2048.75};
    const std::vector<double> large_abs = {8192.0, 16384.0};
    const std::vector<float> rounded = {1024.0f, -2048.0f};
    const auto result = compare_half_dot_products(large, large_abs, rounded, 262, 8192);
    if (!result.passed() || result.exact_half_matches != 2 ||
        result.rounded_reference.max_abs_error != 0.0 ||
        passes_gate(result.high_precision, get_tolerance("Q8_0"))) return 1;

    const double midpoint = 1.0 + 0x1p-11;
    // The neighboring double rounds up directly, but first rounding to float
    // would turn it into an exact midpoint and round down to the even half.
    const double above = std::nextafter(midpoint, 2.0);
    if (round_to_binary16(midpoint) != 1.0f || round_to_binary16(above) != 1.0f + 0x1p-10f) return 2;
    if (!compare_half_dot_products({midpoint}, {midpoint}, {1.0f + 0x1p-10f}, 3, 1).passed()) return 3;
    if (compare_half_dot_products({1.0}, {1.0}, {1.0f + 0x1p-10f}, 3, 1).passed()) return 4;
    if (compare_half_dot_products({1.0}, {1.0}, {1.0f + 0x1p-20f}, 3, 1).passed()) return 5;
    if (!compare_half_dot_products({0x1p-25}, {0x1p-25}, {0.0f}, 2, 1).passed()) return 6;
    if (compare_half_dot_products({65520.0}, {65520.0}, {65504.0f}, 3, 1).passed()) return 7;

    const auto inf = std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    if (compare_half_dot_products({1.0}, {1.0}, {inf}, 3, 1).passed() ||
        compare_half_dot_products({1.0}, {1.0}, {nan}, 3, 1).passed() ||
        compare_half_dot_products({nan}, {1.0}, {1.0f}, 3, 1).passed() ||
        compare_half_dot_products({1.0}, {nan}, {1.0f}, 3, 1).passed()) return 8;

    const auto standard = get_gemv_workloads_for_profile("standard");
    if (standard.size() != 9 || get_gemv_workloads_for_profile("quick").empty()) return 9;
    for (const auto& work : standard) {
        if (work.tokens != 1 || work.name.find("decode_") != 0) return 10;
    }
    return 0;
}
