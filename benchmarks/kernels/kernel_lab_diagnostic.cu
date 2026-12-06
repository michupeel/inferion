// Inferion Kernel Lab — Diagnostic profile for quantized kernel validation
//
// This executable isolates kernel correctness from performance measurement.
// For every quantization format (Q8_0, IQ4_XS, Q4_K, Q6_K, NVFP4_SW) and both
// kernel variants (warp-reduction and unfused), it:
//   1. Generates deterministic nonzero quantized weight fixtures (seeded mt19937)
//   2. Dequantizes them on the CPU with an independent reference implementation
//   3. Computes a double-precision CPU reference GEMV
//   4. Initializes the GPU output buffer with a sentinel value (-999.0f) so any
//      unwritten element is detectable after the kernel runs
//   5. Launches the kernel with full CUDA error checking (launch + sync)
//   6. Compares GPU output against the reference via the numerical correctness gate
//
// NOTE: This program requires a CUDA device at runtime and is NOT executed in
// CPU-only environments; it is built and validated by compilation only.

#include "inferion/kernels/bench_harness.h"
#include "inferion/kernels/model_workloads.h"
#include "inferion/kernels/numerical_correctness.h"
#include "../src/kernels/sm86/ggml_quant_types.h"
#include "../src/kernels/sm86/gemv_q8_0.cuh"
#include "../src/kernels/sm86/gemv_iq4xs.cuh"
#include "../src/kernels/sm86/gemv_q4k.cuh"
#include "../src/kernels/sm86/gemv_q6k.cuh"
#include "../src/kernels/sm86/gemv_nvfp4.cuh"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <cstring>
#include <string>

using namespace inferion::kernels;

// Sentinel written into the GPU output buffer before each kernel launch.
constexpr float SENTINEL_VALUE = -999.0f;

// Small diagnostic matrix size: large enough to exercise multi-block loops in
// every format, small enough for fast iteration on any SM86 device.
constexpr int DIAGNOSTIC_SIZE = 256;

struct DiagnosticResult {
    std::string format;
    std::string kernel_variant;
    std::string workload_name;
    std::string failure_reason;
    int rows = 0, cols = 0, tokens = 1;
    bool passed = false;
    double rel_l2_error = 0.0;
    double cosine_similarity = 0.0;
    double max_abs_error = 0.0;
};

// ============================================================================
// Deterministic nonzero weight fixtures (same scheme as the main benchmark)
// ============================================================================
struct QuantizedTestWeights {
    Format format;
    int rows, cols;
    std::vector<uint8_t> data;
};

QuantizedTestWeights generate_quantized_weights(Format fmt, int rows, int cols, uint32_t seed = 42) {
    QuantizedTestWeights result;
    result.format = fmt;
    result.rows = rows;
    result.cols = cols;

    // Round total element count up to whole quantization blocks so generator,
    // dequantizer, and kernels agree on block layout.
    int block_elems = 0;
    switch (fmt) {
        case Format::Q8_0:     block_elems = QK8_0; break;
        case Format::IQ4_XS:   block_elems = QK_K; break;
        case Format::Q4_K:     block_elems = QK_K; break;
        case Format::Q6_K:     block_elems = QK_K; break;
        case Format::NVFP4_SW: block_elems = QK_NVFP4; break;
        default: break;
    }
    const int total_elems = ((rows * cols + block_elems - 1) / block_elems) * block_elems;

    std::mt19937 rng(seed);

    switch (fmt) {
        case Format::Q8_0: {
            int num_blocks = total_elems / QK8_0;
            result.data.resize(num_blocks * sizeof(block_q8_0));
            for (int b = 0; b < num_blocks; ++b) {
                block_q8_0& blk = reinterpret_cast<block_q8_0*>(result.data.data())[b];
                float scale = 0.01f + 0.09f * (rng() % 1000) / 1000.0f;
                blk.d = __float2half(scale);
                for (int i = 0; i < QK8_0; ++i) {
                    // Force nonzero codes so the fixture is fully nonzero.
                    int8_t q = static_cast<int8_t>((rng() % 127) + 1);
                    if (rng() & 1) q = static_cast<int8_t>(-q);
                    blk.qs[i] = q;
                }
            }
            break;
        }
        case Format::IQ4_XS: {
            int num_blocks = total_elems / QK_K;
            result.data.resize(num_blocks * sizeof(block_iq4_xs));
            for (int b = 0; b < num_blocks; ++b) {
                block_iq4_xs& blk = reinterpret_cast<block_iq4_xs*>(result.data.data())[b];
                // Nonzero super-block scale.
                blk.d = __float2half(0.02f + 0.03f * (rng() % 1000) / 1000.0f);
                // Sub-block scales: low nibble in [1,15] so ls - 32 != 0 and
                // dl = d*(ls-32) is nonzero for every sub-block.
                blk.scales_h = static_cast<uint16_t>((rng() % 3) << 14);
                for (int i = 0; i < 4; ++i) {
                    uint8_t lo = static_cast<uint8_t>(1 + (rng() % 15));
                    uint8_t hi = static_cast<uint8_t>(1 + (rng() % 15)) << 4;
                    blk.scales_l[i] = static_cast<uint8_t>(lo | hi);
                }
                for (int i = 0; i < QK_K / 2; ++i) {
                    // Nonzero 4-bit codes on both nibbles.
                    uint8_t lo = static_cast<uint8_t>(1 + (rng() % 15));
                    uint8_t hi = static_cast<uint8_t>(1 + (rng() % 15)) << 4;
                    blk.qs[i] = static_cast<uint8_t>(lo | hi);
                }
            }
            break;
        }
        case Format::Q4_K: {
            int num_blocks = total_elems / QK_K;
            result.data.resize(num_blocks * sizeof(block_q4_K));
            for (int b = 0; b < num_blocks; ++b) {
                block_q4_K& blk = reinterpret_cast<block_q4_K*>(result.data.data())[b];
                blk.d = __float2half(0.01f + 0.02f * (rng() % 1000) / 1000.0f);
                blk.dmin = __float2half(-0.01f + 0.02f * (rng() % 1000) / 1000.0f);
                for (int i = 0; i < K_SCALE_SIZE; ++i) blk.scales[i] = rng() & 0xFF;
                for (int i = 0; i < QK_K / 2; ++i) blk.qs[i] = rng() & 0xFF;
            }
            break;
        }
        case Format::Q6_K: {
            int num_blocks = total_elems / QK_K;
            result.data.resize(num_blocks * sizeof(block_q6_K));
            for (int b = 0; b < num_blocks; ++b) {
                block_q6_K& blk = reinterpret_cast<block_q6_K*>(result.data.data())[b];
                blk.d = __float2half(0.02f + 0.02f * (rng() % 1000) / 1000.0f);
                for (int i = 0; i < QK_K / 2; ++i) blk.ql[i] = rng() & 0xFF;
                for (int i = 0; i < QK_K / 4; ++i) blk.qh[i] = rng() & 0xFF;
                for (int i = 0; i < QK_K / 16; ++i) blk.scales[i] = static_cast<int8_t>(rng() % 256);
            }
            break;
        }
        case Format::NVFP4_SW: {
            int num_blocks = total_elems / QK_NVFP4;
            result.data.resize(num_blocks * sizeof(block_nvfp4));
            for (int b = 0; b < num_blocks; ++b) {
                block_nvfp4& blk = reinterpret_cast<block_nvfp4*>(result.data.data())[b];
                // UE4M3 sub-block scales: exclude 0x00/0x7F (decode to zero).
                for (int s = 0; s < 4; ++s) {
                    uint8_t ue4m3;
                    do { ue4m3 = static_cast<uint8_t>(rng() & 0xFF); } while (ue4m3 == 0 || ue4m3 == 0x7F);
                    blk.d[s] = ue4m3;
                }
                for (int i = 0; i < QK_NVFP4 / 2; ++i) {
                    // Nonzero E2M1 codes on both nibbles: kvalues_fp4 is zero
                    // only at indices 0 and 8, so restrict to [1,7] and [9,15].
                    uint8_t lo = static_cast<uint8_t>(1 + (rng() % 7));
                    uint8_t hi = static_cast<uint8_t>(9 + (rng() % 7)) << 4;
                    blk.qs[i] = static_cast<uint8_t>(lo | hi);
                }
            }
            break;
        }
    }
    return result;
}

std::vector<float> cpu_dequantize(const QuantizedTestWeights& qw) {
    const size_t total = (size_t)qw.rows * qw.cols;
    std::vector<float> output(total, 0.0f);
    switch (qw.format) {
        case Format::Q8_0: {
            const block_q8_0* blocks = reinterpret_cast<const block_q8_0*>(qw.data.data());
            dequantize_q8_0_cpu(blocks, output.data(), qw.data.size() / sizeof(block_q8_0));
            break;
        }
        case Format::IQ4_XS: {
            const block_iq4_xs* blocks = reinterpret_cast<const block_iq4_xs*>(qw.data.data());
            dequantize_iq4xs_cpu(blocks, output.data(), qw.data.size() / sizeof(block_iq4_xs));
            break;
        }
        case Format::Q4_K: {
            const block_q4_K* blocks = reinterpret_cast<const block_q4_K*>(qw.data.data());
            dequantize_q4k_cpu(blocks, output.data(), qw.data.size() / sizeof(block_q4_K));
            break;
        }
        case Format::Q6_K: {
            const block_q6_K* blocks = reinterpret_cast<const block_q6_K*>(qw.data.data());
            dequantize_q6k_cpu(blocks, output.data(), qw.data.size() / sizeof(block_q6_K));
            break;
        }
        case Format::NVFP4_SW: {
            const block_nvfp4* blocks = reinterpret_cast<const block_nvfp4*>(qw.data.data());
            dequantize_nvfp4_cpu(blocks, output.data(), qw.data.size() / sizeof(block_nvfp4));
            break;
        }
    }
    return output;
}

// Independent double-precision CPU reference GEMV.
std::vector<double> cpu_reference_gemv(const std::vector<float>& W, const std::vector<half>& x, int rows, int cols) {
    std::vector<double> y(rows, 0.0);
    for (int r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int c = 0; c < cols; ++c) {
            sum += static_cast<double>(W[(size_t)r * cols + c]) * static_cast<double>(INFERION_FP16_TO_FP32(x[c]));
        }
        y[r] = sum;
    }
    return y;
}

// ============================================================================
// Diagnostic runner for one (format, variant) pair
// ============================================================================
DiagnosticResult run_diagnostic(Format fmt, const std::string& variant, int rows, int cols) {
    DiagnosticResult dr;
    dr.format = format_name(fmt);
    dr.kernel_variant = variant;
    dr.workload_name = "diagnostic_" + std::to_string(rows) + "x" + std::to_string(cols);
    dr.rows = rows;
    dr.cols = cols;

    auto qw = generate_quantized_weights(fmt, rows, cols);
    auto W_cpu = cpu_dequantize(qw);

    // Sanity: the fixture must be nonzero, otherwise the test is vacuous.
    double w_abs_sum = 0.0;
    for (float v : W_cpu) w_abs_sum += std::fabs(static_cast<double>(v));
    if (w_abs_sum <= 0.0) {
        dr.passed = false;
        dr.failure_reason = "dequantized weights are all zero (vacuous fixture)";
        return dr;
    }

    // Deterministic nonzero input vector.
    std::vector<half> x_host(cols);
    std::mt19937 rng(12345);
    for (int i = 0; i < cols; ++i) {
        float v = static_cast<float>((rng() % 2000) - 1000) / 500.0f;  // [-2, 2]
        if (v == 0.0f) v = 0.5f;
        x_host[i] = __float2half(v);
    }

    auto ref_output = cpu_reference_gemv(W_cpu, x_host, rows, cols);

    double ref_abs_sum = 0.0;
    for (double v : ref_output) ref_abs_sum += std::fabs(v);
    if (ref_abs_sum <= 0.0) {
        dr.passed = false;
        dr.failure_reason = "CPU reference output is all zero";
        return dr;
    }

    // Device buffers with sentinel-initialized output.
    void *dW = nullptr, *dx = nullptr, *dy = nullptr;
    const size_t weight_bytes = qw.data.size();
    const size_t input_bytes = (size_t)cols * sizeof(half);
    const size_t output_bytes = (size_t)rows * sizeof(half);

    INFERION_CUDA_CHECK(cudaMalloc(&dW, weight_bytes));
    INFERION_CUDA_CHECK(cudaMalloc(&dx, input_bytes));
    INFERION_CUDA_CHECK(cudaMalloc(&dy, output_bytes));

    INFERION_CUDA_CHECK(cudaMemcpy(dW, qw.data.data(), weight_bytes, cudaMemcpyHostToDevice));
    INFERION_CUDA_CHECK(cudaMemcpy(dx, x_host.data(), input_bytes, cudaMemcpyHostToDevice));

    // Sentinel-fill the output buffer so unwritten rows are detectable.
    {
        std::vector<half> sentinel(rows);
        for (int i = 0; i < rows; ++i) sentinel[i] = __float2half(SENTINEL_VALUE);
        INFERION_CUDA_CHECK(cudaMemcpy(dy, sentinel.data(), output_bytes, cudaMemcpyHostToDevice));
    }
    // Launch the selected kernel variant with error checking.
    switch (fmt) {
        case Format::Q8_0:
            if (variant == "warp") launch_gemv_q8_0_warp((const block_q8_0*)dW, (const half*)dx, (half*)dy, rows, cols);
            else                   launch_gemv_q8_0_unfused((const block_q8_0*)dW, (const half*)dx, (half*)dy, rows, cols);
            break;
        case Format::IQ4_XS:
            if (variant == "warp") launch_gemv_iq4xs_warp((const block_iq4_xs*)dW, (const half*)dx, (half*)dy, rows, cols);
            else                   launch_gemv_iq4xs_unfused((const block_iq4_xs*)dW, (const half*)dx, (half*)dy, rows, cols);
            break;
        case Format::Q4_K:
            if (variant == "warp") launch_gemv_q4k_warp((const block_q4_K*)dW, (const half*)dx, (half*)dy, rows, cols);
            else                   launch_gemv_q4k_unfused((const block_q4_K*)dW, (const half*)dx, (half*)dy, rows, cols);
            break;
        case Format::Q6_K:
            if (variant == "warp") launch_gemv_q6k_warp((const block_q6_K*)dW, (const half*)dx, (half*)dy, rows, cols);
            else                   launch_gemv_q6k_unfused((const block_q6_K*)dW, (const half*)dx, (half*)dy, rows, cols);
            break;
        case Format::NVFP4_SW:
            if (variant == "warp") launch_gemv_nvfp4_warp((const block_nvfp4*)dW, (const half*)dx, (half*)dy, rows, cols);
            else                   launch_gemv_nvfp4_unfused((const block_nvfp4*)dW, (const half*)dx, (half*)dy, rows, cols);
            break;
    }

    INFERION_CUDA_CHECK(cudaGetLastError());
    cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) {
        dr.passed = false;
        dr.failure_reason = std::string("kernel execution failed: ") + cudaGetErrorString(sync_err);
        cudaFree(dW); cudaFree(dx); cudaFree(dy);
        return dr;
    }

    std::vector<half> y_host(rows);
    INFERION_CUDA_CHECK(cudaMemcpy(y_host.data(), dy, output_bytes, cudaMemcpyDeviceToHost));

    // Detect sentinel values that survived the kernel (unwritten rows).
    int sentinel_hits = 0;
    for (int i = 0; i < rows; ++i) {
        if (__half2float(y_host[i]) == SENTINEL_VALUE) sentinel_hits++;
    }

    std::vector<float> y_float(rows);
    for (int i = 0; i < rows; ++i) y_float[i] = __half2float(y_host[i]);

    auto metrics = compute_error_metrics(ref_output, y_float);
    auto tolerance = get_tolerance(format_name(fmt));
    dr.passed = passes_gate(metrics, tolerance);
    dr.rel_l2_error = metrics.relative_l2_error;
    dr.cosine_similarity = metrics.cosine_similarity;
    dr.max_abs_error = metrics.max_abs_error;

    if (sentinel_hits > 0) {
        dr.passed = false;
        dr.failure_reason = std::to_string(sentinel_hits) + " output rows still hold sentinel value";
    } else if (!dr.passed) {
        dr.failure_reason = diagnose_gate_failure(metrics, tolerance);
    }

    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
    return dr;
}

int main(int argc, char** argv) {
    printf("=== Inferion Kernel Lab Diagnostic ===\n");
    printf("Formats: Q8_0, IQ4_XS, Q4_K, Q6_K, NVFP4_SW | Variants: warp, unfused\n");
    printf("Matrix size: %dx%d | Sentinel: %.1f\n", DIAGNOSTIC_SIZE, DIAGNOSTIC_SIZE, SENTINEL_VALUE);

    int device_id = 0;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--device" && i + 1 < argc) device_id = atoi(argv[++i]);
    }

    INFERION_CUDA_CHECK(cudaSetDevice(device_id));
    cudaDeviceProp prop{};
    INFERION_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    printf("Device %d: %s (SM%d%d)\n\n", device_id, prop.name, prop.major, prop.minor);

    const Format formats[] = {Format::Q8_0, Format::IQ4_XS, Format::Q4_K, Format::Q6_K, Format::NVFP4_SW};
    const char* variants[] = {"warp", "unfused"};

    std::vector<DiagnosticResult> results;
    for (Format fmt : formats) {
        for (const char* v : variants) {
            auto dr = run_diagnostic(fmt, v, DIAGNOSTIC_SIZE, DIAGNOSTIC_SIZE);
            results.push_back(dr);
            printf("[%s/%s] %s", dr.format.c_str(), dr.kernel_variant.c_str(), dr.passed ? "PASS" : "FAIL");
            if (dr.passed) {
                printf(" (L2=%.6f, cos=%.6f, max_abs=%.4f)\n", dr.rel_l2_error, dr.cosine_similarity, dr.max_abs_error);
            } else {
                printf(" - %s\n", dr.failure_reason.c_str());
            }
        }
    }

    int passed = 0, failed = 0;
    for (const auto& r : results) { if (r.passed) passed++; else failed++; }

    printf("\n=== DIAGNOSTIC SUMMARY ===\nTotal: %zu | Passed: %d | Failed: %d\n",
           results.size(), passed, failed);
    return failed > 0 ? 1 : 0;
}
