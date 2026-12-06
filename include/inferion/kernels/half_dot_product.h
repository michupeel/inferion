#pragma once

#include "inferion/kernels/numerical_correctness.h"

#include <cuda_fp16.h>
#include <stdexcept>

namespace inferion::kernels {

struct HalfOutputComparison {
    ErrorMetrics high_precision;
    ErrorMetrics rounded_reference;
    std::size_t exact_half_matches = 0;
    std::size_t outside_roundoff_bound = 0;

    bool passed() const {
        return !high_precision.has_nan_or_inf && !rounded_reference.has_nan_or_inf &&
               outside_roundoff_bound == 0;
    }
};

inline float round_to_binary16(double value) {
    return __half2float(__double2half(value));
}

// Compare a FP32 dot product with an FP16 store against its FP64 reference.
// For normalized products and round-to-nearest, the forward error is bounded by
// gamma(k) * sum(|w_i*x_i|), where gamma(k) = k*u/(1-k*u) and k is the
// maximum number of FP32 roundings along any term's path, including its product.
// Round the interval endpoints directly from FP64 to binary16. This handles
// ties, binade boundaries and subnormals without a fixed absolute tolerance.
inline HalfOutputComparison compare_half_dot_products(
    const std::vector<double>& reference, const std::vector<double>& abs_products,
    const std::vector<float>& output, int fp32_roundings, int terms) {
    if (reference.empty() || reference.size() != output.size() ||
        reference.size() != abs_products.size() || fp32_roundings <= 0 || terms <= 0 ||
        fp32_roundings >= (1 << 24)) {
        throw std::invalid_argument("invalid FP16 dot product comparison");
    }
    const double fp32_ku = fp32_roundings * 0x1p-24;
    const double fp64_ku = terms * 0x1p-53;
    const double gamma32 = fp32_ku / (1.0 - fp32_ku);
    const double gamma64 = fp64_ku / (1.0 - fp64_ku);

    HalfOutputComparison result;
    std::vector<double> rounded(reference.size());
    for (std::size_t i = 0; i < reference.size(); ++i) {
        rounded[i] = round_to_binary16(reference[i]);
        if (!std::isfinite(rounded[i]) || !std::isfinite(output[i]) ||
            !std::isfinite(abs_products[i]) || abs_products[i] < 0.0) {
            ++result.outside_roundoff_bound;
            continue;
        }
        // Include rounding in the FP64 reference and magnitude accumulation.
        const double radius = (gamma32 + gamma64) * (abs_products[i] / (1.0 - gamma64));
        const float lo = round_to_binary16(reference[i] - radius);
        const float hi = round_to_binary16(reference[i] + radius);
        result.exact_half_matches += output[i] == rounded[i];
        result.outside_roundoff_bound += output[i] < lo || output[i] > hi ||
                                         output[i] != round_to_binary16(output[i]);
    }
    result.high_precision = compute_error_metrics(reference, output);
    result.rounded_reference = compute_error_metrics(rounded, output);
    return result;
}

}  // namespace inferion::kernels
