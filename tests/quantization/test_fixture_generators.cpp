// Inferion Kernel Lab — IQ4_XS and NVFP4 fixture generator validation (CPU-only)
// Verifies that the deterministic nonzero weight fixtures used by the diagnostic
// and benchmark executables produce nonzero dequantized weights and nonzero
// CPU reference GEMV outputs. No CUDA device required.
#include "inferion/kernels/bench_harness.h"
#include "../src/kernels/sm86/ggml_quant_types.h"
// The .cuh files contain device code that only compiles under nvcc. When
// INFERION_CPU_ONLY_KERNELS is defined (set by CMake for this target), the
// headers expose only the host-side dequantization references and skip the
// __global__ kernels and launchers.
#include "../src/kernels/sm86/gemv_iq4xs.cuh"
#include "../src/kernels/sm86/gemv_nvfp4.cuh"

#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <string>

using namespace inferion::kernels;

struct QuantizedTestWeights {
    Format format;
    int rows, cols;
    std::vector<uint8_t> data;
};

// Fixture generator identical to the one in kernel_lab_diagnostic.cu.
QuantizedTestWeights generate_quantized_weights(Format fmt, int rows, int cols, uint32_t seed = 42) {
    QuantizedTestWeights result;
    result.format = fmt;
    result.rows = rows;
    result.cols = cols;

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
        case Format::IQ4_XS: {
            int num_blocks = total_elems / QK_K;
            result.data.resize(num_blocks * sizeof(block_iq4_xs));
            for (int b = 0; b < num_blocks; ++b) {
                block_iq4_xs& blk = reinterpret_cast<block_iq4_xs*>(result.data.data())[b];
                blk.d = __float2half(0.02f + 0.03f * (rng() % 1000) / 1000.0f);
                blk.scales_h = static_cast<uint16_t>((rng() % 3) << 14);
                for (int i = 0; i < 4; ++i) {
                    uint8_t lo = static_cast<uint8_t>(1 + (rng() % 15));
                    uint8_t hi = static_cast<uint8_t>(1 + (rng() % 15)) << 4;
                    blk.scales_l[i] = static_cast<uint8_t>(lo | hi);
                }
                for (int i = 0; i < QK_K / 2; ++i) {
                    uint8_t lo = static_cast<uint8_t>(1 + (rng() % 15));
                    uint8_t hi = static_cast<uint8_t>(1 + (rng() % 15)) << 4;
                    blk.qs[i] = static_cast<uint8_t>(lo | hi);
                }
            }
            break;
        }
        case Format::NVFP4_SW: {
            int num_blocks = total_elems / QK_NVFP4;
            result.data.resize(num_blocks * sizeof(block_nvfp4));
            for (int b = 0; b < num_blocks; ++b) {
                block_nvfp4& blk = reinterpret_cast<block_nvfp4*>(result.data.data())[b];
                for (int s = 0; s < 4; ++s) {
                    uint8_t ue4m3;
                    do { ue4m3 = static_cast<uint8_t>(rng() & 0xFF); } while (ue4m3 == 0 || ue4m3 == 0x7F);
                    blk.d[s] = ue4m3;
                }
                for (int i = 0; i < QK_NVFP4 / 2; ++i) {
                    uint8_t lo = static_cast<uint8_t>(1 + (rng() % 7));
                    uint8_t hi = static_cast<uint8_t>(9 + (rng() % 7)) << 4;
                    blk.qs[i] = static_cast<uint8_t>(lo | hi);
                }
            }
            break;
        }
        default:
            printf("  FAIL: unsupported format in fixture generator\n");
            break;
    }
    return result;
}

std::vector<float> cpu_dequantize(const QuantizedTestWeights& qw) {
    const size_t total = (size_t)qw.rows * qw.cols;
    std::vector<float> output(total, 0.0f);
    switch (qw.format) {
        case Format::IQ4_XS: {
            const block_iq4_xs* blocks = reinterpret_cast<const block_iq4_xs*>(qw.data.data());
            dequantize_iq4xs_cpu(blocks, output.data(), qw.data.size() / sizeof(block_iq4_xs));
            break;
        }
        case Format::NVFP4_SW: {
            const block_nvfp4* blocks = reinterpret_cast<const block_nvfp4*>(qw.data.data());
            dequantize_nvfp4_cpu(blocks, output.data(), qw.data.size() / sizeof(block_nvfp4));
            break;
        }
        default: break;
    }
    return output;
}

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

bool check_fixture_nonzero(Format fmt, const char* name) {
    constexpr int rows = 64, cols = 512;
    bool ok = true;

    auto qw = generate_quantized_weights(fmt, rows, cols);
    if (qw.data.empty()) {
        printf("  FAIL [%s]: generated weight buffer is empty\n", name);
        return false;
    }

    auto W = cpu_dequantize(qw);
    int nonzero_weights = 0;
    double w_abs_sum = 0.0;
    for (float v : W) {
        if (v != 0.0f) nonzero_weights++;
        w_abs_sum += std::fabs(static_cast<double>(v));
    }
    if (nonzero_weights == 0 || w_abs_sum <= 0.0) {
        printf("  FAIL [%s]: dequantized weights are all zero (%d nonzero of %zu)\n",
               name, nonzero_weights, W.size());
        ok = false;
    } else {
        printf("  PASS [%s]: %d/%zu dequantized weights nonzero (sum|w|=%.4f)\n",
               name, nonzero_weights, W.size(), w_abs_sum);
    }

    // Deterministic nonzero input vector.
    std::vector<half> x_host(cols);
    std::mt19937 rng(12345);
    for (int i = 0; i < cols; ++i) {
        float v = static_cast<float>((rng() % 2000) - 1000) / 500.0f;
        if (v == 0.0f) v = 0.5f;
        x_host[i] = __float2half(v);
    }

    auto ref = cpu_reference_gemv(W, x_host, rows, cols);
    int nonzero_outputs = 0;
    for (double v : ref) if (v != 0.0) nonzero_outputs++;
    if (nonzero_outputs == 0) {
        printf("  FAIL [%s]: CPU reference GEMV output is all zero\n", name);
        ok = false;
    } else {
        printf("  PASS [%s]: %d/%zu reference outputs nonzero\n", name, nonzero_outputs, ref.size());
    }

    // Determinism: regenerating with the same seed must produce identical bytes.
    auto qw2 = generate_quantized_weights(fmt, rows, cols);
    if (qw2.data != qw.data) {
        printf("  FAIL [%s]: fixture generation is not deterministic for a fixed seed\n", name);
        ok = false;
    } else {
        printf("  PASS [%s]: fixture generation deterministic (seed=42)\n", name);
    }

    return ok;
}

int main() {
    printf("=== Inferion IQ4_XS / NVFP4 Fixture Generator Tests (CPU-only) ===\n\n");

    bool all_passed = true;
    all_passed &= check_fixture_nonzero(Format::IQ4_XS, "IQ4_XS");
    all_passed &= check_fixture_nonzero(Format::NVFP4_SW, "NVFP4_SW");

    printf("\n=== Summary ===\n%s\n", all_passed ? "All tests PASSED" : "Some tests FAILED");
    return all_passed ? 0 : 1;
}
