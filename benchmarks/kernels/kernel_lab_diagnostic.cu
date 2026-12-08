// Inferion Kernel Lab diagnostic for shared CPU fixtures and CUDA GEMV.
#include "inferion/kernels/half_dot_product.h"
#include "kernels/sm86/quantized_fixtures.h"

#include <cstdlib>
#include <string>

using namespace inferion::kernels;

// Sentinel written into the GPU output buffer before each kernel launch.
constexpr float SENTINEL_VALUE = -999.0f;

struct DiagnosticResult {
    std::string format;
    std::string kernel_variant;
    std::string failure_reason;
    bool passed = false;
    double rel_l2_error = 0.0;
    double cosine_similarity = 0.0;
    double max_abs_error = 0.0;
    double rounded_max_abs_error = 0.0;
};

template<class Block>
Block first_block(const QuantizedTestWeights& fixture) {
    Block block;
    std::memcpy(&block, fixture.data.data(), sizeof(block));
    printf("  first block (%zu bytes):", sizeof(block));
    for (std::size_t i = 0; i < sizeof(block); ++i) printf(" %02x", unsigned(fixture.data[i]));
    printf("\n");
    return block;
}

void print_scales(const QuantizedTestWeights& fixture) {
    switch (fixture.format) {
        case Format::Q8_0: {
            const auto block = first_block<block_q8_0>(fixture);
            printf("  scale: %g", INFERION_FP16_TO_FP32(block.d));
            break;
        }
        case Format::IQ4_XS: {
            const auto block = first_block<block_iq4_xs>(fixture);
            const float d = INFERION_FP16_TO_FP32(block.d);
            printf("  base scale: %g | subgroup scales:", d);
            for (int i = 0; i < QK_K / QK4_NL; ++i) printf(" %g", d * iq4xs_scale(block, i));
            break;
        }
        case Format::Q4_K: {
            const auto block = first_block<block_q4_K>(fixture);
            const float d = INFERION_FP16_TO_FP32(block.d);
            const float dmin = INFERION_FP16_TO_FP32(block.dmin);
            printf("  base scale: %g | base min: %g | subgroup (scale, min):", d, dmin);
            for (int i = 0; i < 8; ++i) {
                uint8_t scale, min;
                get_scale_min_k4(i, block.scales, &scale, &min);
                printf(" (%g, %g)", d * scale, dmin * min);
            }
            break;
        }
        case Format::Q6_K: {
            const auto block = first_block<block_q6_K>(fixture);
            const float d = INFERION_FP16_TO_FP32(block.d);
            printf("  base scale: %g | subgroup scales:", d);
            for (auto scale : block.scales) printf(" %g", d * scale);
            break;
        }
        case Format::NVFP4_SW: {
            const auto block = first_block<block_nvfp4>(fixture);
            printf("  UE4M3 subgroup scales (for doubled E2M1):");
            for (auto scale : block.d) printf(" %g", ue4m3_to_fp32(scale));
            break;
        }
        default: return;
    }
    printf("\n");
}

bool check_cpu_reference(const QuantizedTestWeights& fixture, const std::vector<float>& weights,
                         const std::vector<double>& reference) {
    const auto weight_stats = reference_stats(weights);
    const auto ref_stats = reference_stats(reference);
    const bool passed = weight_stats.valid() && ref_stats.valid();
    printf("[%s/CPU] %s\n", format_name(fixture.format), passed ? "PASS" : "FAIL");
    print_scales(fixture);
    printf("  weights[0,15,16,31,32,63]:");
    for (int i : {0, 15, 16, 31, 32, 63}) printf(" %g", weights[i]);
    printf("\n  weights: L2=%.9g, nonzero=%zu, NaN=%zu, Inf=%zu\n",
           weight_stats.l2, weight_stats.nonzero, weight_stats.nans, weight_stats.infinities);
    printf("  reference: first=%g, L2=%.9g, nonzero=%zu, NaN=%zu, Inf=%zu\n",
           reference[0], ref_stats.l2, ref_stats.nonzero, ref_stats.nans, ref_stats.infinities);
    return passed;
}

DiagnosticResult run_gpu_diagnostic(const QuantizedTestWeights& qw, const std::vector<half>& x_host,
                                    const std::vector<double>& ref_output, const std::vector<double>& abs_products,
                                    const std::string& variant) {
    const auto fmt = qw.format;
    const int rows = qw.rows, cols = qw.cols;
    DiagnosticResult dr;
    dr.format = format_name(fmt);
    dr.kernel_variant = variant;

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

    const auto comparison = compare_half_dot_products(ref_output, abs_products, y_float,
        quantized_fp32_roundings(fmt, cols, variant == "warp"), cols);
    const auto& metrics = comparison.high_precision;
    dr.passed = comparison.passed();
    dr.rounded_max_abs_error = comparison.rounded_reference.max_abs_error;
    dr.rel_l2_error = metrics.relative_l2_error;
    dr.cosine_similarity = metrics.cosine_similarity;
    dr.max_abs_error = metrics.max_abs_error;

    if (sentinel_hits > 0) {
        dr.passed = false;
        dr.failure_reason = std::to_string(sentinel_hits) + " output rows still hold sentinel value";
    } else if (!dr.passed) {
        dr.failure_reason = std::to_string(comparison.outside_roundoff_bound) +
                            " rows outside FP32 accumulation and FP16 rounding bound (NaN=" +
                            std::to_string(metrics.nan_count) + ", Inf=" + std::to_string(metrics.inf_count) + ")";
    }

    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
    return dr;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--write-fixtures") {
        return write_fixture_bytes(argv[2]) ? 0 : 1;
    }

    bool cpu_only = false;
    int device_id = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--cpu-only") cpu_only = true;
        else if (arg == "--device" && i + 1 < argc) device_id = atoi(argv[++i]);
        else {
            fprintf(stderr, "Usage: %s [--cpu-only] [--device N] | --write-fixtures PATH\n", argv[0]);
            return 2;
        }
    }

    printf("=== Inferion Kernel Lab Diagnostic ===\n");
    printf("Matrix size: %dx%d\n", diagnostic_size, diagnostic_size);
    const bool half_ok = check_half_conversions();
    const auto input = generate_fixture_input(diagnostic_size);
    printf("  activation samples (FP16 bits -> FP32):");
    for (int i = 0; i < 4; ++i) {
        printf(" %04x -> %g", unsigned(static_cast<__half_raw>(input[i]).x), INFERION_FP16_TO_FP32(input[i]));
    }
    printf("\n");

    struct PreparedFixture {
        QuantizedTestWeights weights;
        std::vector<double> reference, abs_products;
    };
    std::vector<PreparedFixture> fixtures;
    for (auto fmt : quantized_formats) {
        auto weights = generate_quantized_weights(fmt, diagnostic_size, diagnostic_size);
        const auto decoded = cpu_dequantize(weights);
        std::vector<double> abs_products;
        auto reference = cpu_reference_gemv(decoded, input, diagnostic_size, diagnostic_size, &abs_products);
        if (check_cpu_reference(weights, decoded, reference)) {
            fixtures.push_back({std::move(weights), std::move(reference), std::move(abs_products)});
        }
    }

    const auto total = sizeof(quantized_formats) / sizeof(quantized_formats[0]);
    printf("\n=== CPU REFERENCE SUMMARY ===\nTotal: %zu | Passed: %zu | Failed: %zu\n",
           total, fixtures.size(), total - fixtures.size());
    const bool cpu_passed = half_ok && fixtures.size() == total;
    if (cpu_only || !cpu_passed) return cpu_passed ? 0 : 1;

    INFERION_CUDA_CHECK(cudaSetDevice(device_id));
    cudaDeviceProp prop{};
    INFERION_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    printf("Device %d: %s (SM%d%d) | Sentinel: %.1f\n\n", device_id, prop.name, prop.major, prop.minor, SENTINEL_VALUE);

    int passed = 0, failed = 0;
    for (const auto& fixture : fixtures) {
        for (const char* variant : {"warp", "unfused"}) {
            const auto dr = run_gpu_diagnostic(fixture.weights, input, fixture.reference, fixture.abs_products, variant);
            printf("[%s/%s] %s", dr.format.c_str(), dr.kernel_variant.c_str(), dr.passed ? "PASS" : "FAIL");
            if (dr.passed) {
                ++passed;
                printf(" (L2=%.6f, cos=%.6f, FP64 max_abs=%.4f, FP16 max_abs=%.4f)\n",
                       dr.rel_l2_error, dr.cosine_similarity, dr.max_abs_error, dr.rounded_max_abs_error);
            } else {
                ++failed;
                printf(" - %s\n", dr.failure_reason.c_str());
            }
        }
    }

    printf("\n=== DIAGNOSTIC SUMMARY ===\nTotal: %d | Passed: %d | Failed: %d\n",
           passed + failed, passed, failed);
    return failed > 0 ? 1 : 0;
}
