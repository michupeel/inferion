// Inferion Kernel Lab — Numerical correctness framework
#pragma once
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <limits>

namespace inferion::kernels {

struct ErrorMetrics {
    double max_abs_error = 0.0;
    double mean_abs_error = 0.0;
    double relative_l2_error = 0.0;
    double cosine_similarity = 1.0;
    int nan_count = 0;
    int inf_count = 0;
    bool has_nan_or_inf = false;
};

inline ErrorMetrics compute_error_metrics(
    const std::vector<double>& ref, const std::vector<float>& test) {
    ErrorMetrics m;
    if (ref.size() != test.size()) { m.has_nan_or_inf = true; return m; }
    size_t n = ref.size();
    double sum_abs = 0, sq_ref = 0, sq_diff = 0, dot = 0, norm_t = 0;
    for (size_t i = 0; i < n; ++i) {
        float tv = test[i];
        if (std::isnan(tv)) { m.nan_count++; continue; }
        if (std::isinf(tv)) { m.inf_count++; continue; }
        double rv = ref[i], diff = std::abs((double)tv - rv);
        sum_abs += diff; m.max_abs_error = std::max(m.max_abs_error, diff);
        sq_ref += rv * rv; sq_diff += diff * diff;
        dot += (double)tv * rv; norm_t += (double)tv * tv;
    }
    m.mean_abs_error = (m.nan_count + m.inf_count > 0) ? -1 : sum_abs / n;
    m.relative_l2_error = (sq_ref > 0) ? std::sqrt(sq_diff / sq_ref) : 0;
    double denom = std::sqrt(norm_t * sq_ref);
    m.cosine_similarity = (denom > 0) ? dot / denom : 1;
    m.has_nan_or_inf = (m.nan_count > 0 || m.inf_count > 0);
    return m;
}

inline std::vector<double> ref_gemv_f64(
    const std::vector<float>& w, const std::vector<float>& x, int rows, int cols) {
    std::vector<double> y(rows, 0.0);
    for (int r = 0; r < rows; ++r) {
        double s = 0; const float* wr = w.data() + (size_t)r * cols;
        for (int c = 0; c < cols; ++c) s += (double)wr[c] * (double)x[c];
        y[r] = s;
    }
    return y;
}

inline std::vector<double> ref_gemm_f64(
    const std::vector<float>& w, const std::vector<float>& x,
    int rows, int cols, int tokens) {
    std::vector<double> y((size_t)rows * tokens, 0.0);
    for (int r = 0; r < rows; ++r)
        for (int t = 0; t < tokens; ++t) {
            double s = 0; const float* wr = w.data() + (size_t)r * cols;
            const float* xc = x.data() + (size_t)t * cols;
            for (int c = 0; c < cols; ++c) s += (double)wr[c] * (double)xc[c];
            y[(size_t)r * tokens + t] = s;
        }
    return y;
}

struct Tolerance { double max_abs, mean_abs, rel_l2, min_cos; };

inline Tolerance get_tolerance(const std::string& fmt) {
    if (fmt == "FP16") return {1e-3, 1e-4, 1e-3, 0.9999};
    if (fmt == "BF16") return {1e-2, 1e-3, 1e-2, 0.999};
    if (fmt == "Q8_0") return {0.1, 0.01, 0.05, 0.99};
    if (fmt == "Q4_K" || fmt == "IQ4_XS") return {0.5, 0.05, 0.15, 0.95};
    if (fmt == "Q6_K") return {0.2, 0.02, 0.08, 0.98};
    return {1.0, 0.1, 0.2, 0.90};
}

inline bool passes_gate(const ErrorMetrics& m, const Tolerance& t) {
    if (m.has_nan_or_inf) return false;
    if (m.max_abs_error > t.max_abs) return false;
    if (m.mean_abs_error >= 0 && m.mean_abs_error > t.mean_abs) return false;
    if (m.relative_l2_error > t.rel_l2) return false;
    if (m.cosine_similarity < t.min_cos) return false;
    return true;
}

}  // namespace inferion::kernels