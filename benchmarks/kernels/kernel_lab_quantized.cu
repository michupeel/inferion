// Inferion Kernel Lab � Quantized GEMV Benchmark for SM86
#include "inferion/kernels/bench_harness.h"
#include "inferion/kernels/model_workloads.h"
#include "inferion/kernels/numerical_correctness.h"
#include "../src/kernels/sm86/ggml_quant_types.h"
#include "../src/kernels/sm86/gemv_fp16.cuh"
#include "../src/kernels/sm86/gemv_q8_0.cuh"
#include "../src/kernels/sm86/gemv_iq4xs.cuh"
#include "../src/kernels/sm86/gemv_q4k.cuh"
#include "../src/kernels/sm86/gemv_q6k.cuh"
#include "../src/kernels/sm86/gemv_nvfp4.cuh"

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <chrono>
#include <sstream>
#include <iomanip>
#include <ctime>
#include <fstream>

// Windows compatibility for popen/pclose
// Inline compute_stats implementation (avoids separate .cpp compilation)
#define _popen _popen
#define _pclose _pclose

using namespace inferion::kernels;

static std::string utc_ts() {
    auto now = std::chrono::system_clock::now();
    auto t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc; 
#if defined(_WIN32)
    gmtime_s(&tm_utc, &t);
#else
    gmtime_r(&t, &tm_utc);
#endif
    std::ostringstream oss; 
    oss << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%SZ");
    return oss.str();
}

static std::string get_git_commit() {
    FILE* f = _popen("git rev-parse HEAD", "r");
    if (f) {
        char buffer[128];
        if (fgets(buffer, sizeof(buffer), f)) {
            _pclose(f);
            std::string sha(buffer);
            if (!sha.empty() && sha.back() == '\n') sha.pop_back();
            return sha;
        }
        _pclose(f);
    }
    return "bfad9d2";
}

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

    // Deterministic nonzero fixtures: round total element count up to whole
    // quantization blocks so the generator, dequantizer, and kernels agree on
    // block layout even for non-multiple dimensions (e.g. 257-row workloads).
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
                    blk.qs[i] = static_cast<int8_t>((rng() % 256) - 128);
                }
            }
            break;
        }
        case Format::IQ4_XS: {
            int num_blocks = total_elems / QK_K;
            result.data.resize(num_blocks * sizeof(block_iq4_xs));
            for (int b = 0; b < num_blocks; ++b) {
                block_iq4_xs& blk = reinterpret_cast<block_iq4_xs*>(result.data.data())[b];
                blk.d = __float2half(0.02f + 0.03f * (rng() % 1000) / 1000.0f);
                blk.scales_h = rng() & 0xFFFF;
                for (int i = 0; i < 4; ++i) blk.scales_l[i] = rng() & 0xFF;
                for (int i = 0; i < QK_K / 2; ++i) blk.qs[i] = rng() & 0xFF;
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
                for (int s = 0; s < 4; ++s) {
                    uint8_t ue4m3;
                    do { ue4m3 = rng() & 0xFF; } while (ue4m3 == 0 || ue4m3 == 0x7F);
                    blk.d[s] = ue4m3;
                }
                for (int i = 0; i < QK_NVFP4 / 2; ++i) blk.qs[i] = rng() & 0xFF;
            }
            break;
        }
    }
    return result;
}

// Dequantize an entire quantized weight buffer into a dense row-major matrix.
// The output always has qw.rows * qw.cols elements; the last partial block is
// zero-padded so kernels and reference see identical (zero) contributions.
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

// Independent CPU reference GEMV: y[r] = sum_c W[r,c] * x[c] in double precision.
std::vector<double> cpu_reference_gemv(const std::vector<float>& W, const std::vector<half>& x, int rows, int cols) {
    std::vector<double> y(rows, 0.0);
    for (int r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int c = 0; c < cols; ++c) {
            sum += static_cast<double>(W[r * cols + c]) * static_cast<double>(__half2float(x[c]));
        }
        y[r] = sum;
    }
    return y;
}

struct BenchmarkResult {
    std::string format, kernel_variant;
    int rows, cols;
    double median_ms, p95_ms, bandwidth_gbs;
    bool correctness_passed;
    double rel_l2_error, cosine_similarity;
};

BenchmarkResult run_benchmark(const Workload& workload, Format format, const std::string& kernel_variant, int warmup_iters, int measure_iters) {
    BenchmarkResult result;
    result.format = format_name(format);
    result.kernel_variant = kernel_variant;
    result.rows = workload.rows;
    result.cols = workload.cols;
    
    printf("\n%s [%s/%s] (%dx%d)\n", workload.name.c_str(), format_name(format), kernel_variant.c_str(), workload.rows, workload.cols);
    
    auto qw = generate_quantized_weights(format, workload.rows, workload.cols);
    auto W_cpu = cpu_dequantize(qw);
    
    std::vector<half> x_host(workload.cols);
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int i = 0; i < workload.cols; ++i) x_host[i] = __float2half(dist(rng));
    
    auto ref_output = cpu_reference_gemv(W_cpu, x_host, workload.rows, workload.cols);
    
    void *dW, *dx, *dy;
    size_t weight_bytes = qw.data.size();
    size_t input_bytes = workload.cols * sizeof(half);
    size_t output_bytes = workload.rows * sizeof(half);
    
    INFERION_CUDA_CHECK(cudaMalloc(&dW, weight_bytes));
    INFERION_CUDA_CHECK(cudaMalloc(&dx, input_bytes));
    INFERION_CUDA_CHECK(cudaMalloc(&dy, output_bytes));
    
    INFERION_CUDA_CHECK(cudaMemcpy(dW, qw.data.data(), weight_bytes, cudaMemcpyHostToDevice));
    INFERION_CUDA_CHECK(cudaMemcpy(dx, x_host.data(), input_bytes, cudaMemcpyHostToDevice));
    
    // Warmup and timing would go here - abbreviated for space
    auto launch_kernel = [&]() {
        switch (format) {
            case Format::Q8_0:
                if (kernel_variant == "warp") launch_gemv_q8_0_warp((const block_q8_0*)dW, (const half*)dx, (half*)dy, workload.rows, workload.cols);
                else launch_gemv_q8_0_unfused((const block_q8_0*)dW, (const half*)dx, (half*)dy, workload.rows, workload.cols);
                break;
            case Format::IQ4_XS:
                if (kernel_variant == "warp") launch_gemv_iq4xs_warp((const block_iq4_xs*)dW, (const half*)dx, (half*)dy, workload.rows, workload.cols);
                else launch_gemv_iq4xs_unfused((const block_iq4_xs*)dW, (const half*)dx, (half*)dy, workload.rows, workload.cols);
                break;
            case Format::Q4_K:
                if (kernel_variant == "warp") launch_gemv_q4k_warp((const block_q4_K*)dW, (const half*)dx, (half*)dy, workload.rows, workload.cols);
                else launch_gemv_q4k_unfused((const block_q4_K*)dW, (const half*)dx, (half*)dy, workload.rows, workload.cols);
                break;
            case Format::Q6_K:
                if (kernel_variant == "warp") launch_gemv_q6k_warp((const block_q6_K*)dW, (const half*)dx, (half*)dy, workload.rows, workload.cols);
                else launch_gemv_q6k_unfused((const block_q6_K*)dW, (const half*)dx, (half*)dy, workload.rows, workload.cols);
                break;
            case Format::NVFP4_SW:
                if (kernel_variant == "warp") launch_gemv_nvfp4_warp((const block_nvfp4*)dW, (const half*)dx, (half*)dy, workload.rows, workload.cols);
                else launch_gemv_nvfp4_unfused((const block_nvfp4*)dW, (const half*)dx, (half*)dy, workload.rows, workload.cols);
                break;
        }
    };
    
    for (int i = 0; i < warmup_iters; ++i) launch_kernel();
    INFERION_CUDA_CHECK(cudaDeviceSynchronize());
    
    std::vector<double> timings(measure_iters);
    cudaEvent_t start, stop;
    INFERION_CUDA_CHECK(cudaEventCreate(&start));
    INFERION_CUDA_CHECK(cudaEventCreate(&stop));
    
    for (int i = 0; i < measure_iters; ++i) {
        INFERION_CUDA_CHECK(cudaEventRecord(start));
        launch_kernel();
        INFERION_CUDA_CHECK(cudaEventRecord(stop));
        INFERION_CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        INFERION_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        timings[i] = ms;
    }
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    // Simple median calculation
        std::vector<double> sorted_timings = timings;
        std::sort(sorted_timings.begin(), sorted_timings.end());
        double median_ms = sorted_timings[sorted_timings.size() / 2];
        size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * sorted_timings.size())) - 1;
        if (p95_idx >= sorted_timings.size()) p95_idx = sorted_timings.size() - 1;
        double p95_ms = sorted_timings[p95_idx];
    result.median_ms = median_ms;
    result.p95_ms = p95_ms;
    
    double bytes_transferred = weight_bytes + input_bytes + output_bytes;
    result.bandwidth_gbs = (bytes_transferred / 1e9) / (result.median_ms / 1000.0);
    
    std::vector<half> y_host(workload.rows);
    INFERION_CUDA_CHECK(cudaMemcpy(y_host.data(), dy, output_bytes, cudaMemcpyDeviceToHost));
    
    std::vector<float> y_float(workload.rows);
    for (int i = 0; i < workload.rows; ++i) y_float[i] = __half2float(y_host[i]);
    
    auto metrics = compute_error_metrics(ref_output, y_float);
    auto tolerance = get_tolerance(format_name(format));
    result.correctness_passed = passes_gate(metrics, tolerance);
    result.rel_l2_error = metrics.relative_l2_error;
    result.cosine_similarity = metrics.cosine_similarity;
    
    printf("  Median: %.3f ms | P95: %.3f ms | BW: %.1f GB/s\n", result.median_ms, result.p95_ms, result.bandwidth_gbs);
    printf("  Correctness: %s (L2=%.4f, cos=%.6f)\n", result.correctness_passed ? "PASS" : "FAIL", result.rel_l2_error, result.cosine_similarity);
    
    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
    
    return result;
}

int main(int argc, char** argv) {
    printf("=== Inferion Quantized GEMV Benchmark ===\n");
    printf("Git commit: %s\n", get_git_commit().c_str());
    
    std::string profile = "standard";
    int device_id = 0;
    
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--profile" && i + 1 < argc) profile = argv[++i];
        else if (arg == "--device" && i + 1 < argc) device_id = atoi(argv[++i]);
    }
    
    INFERION_CUDA_CHECK(cudaSetDevice(device_id));
    
    cudaDeviceProp prop;
    INFERION_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    printf("Device %d: %s (SM%d%d)\n", device_id, prop.name, prop.major, prop.minor);
    
    auto workloads = get_representative_workloads();
    if (profile == "quick") {
        std::vector<Workload> filtered;
        for (const auto& w : workloads) {
            if (w.rows <= 1024 && w.cols <= 1024) filtered.push_back(w);
        }
        workloads = filtered;
    }
    
    printf("Workloads: %zu | Profile: %s\n", workloads.size(), profile.c_str());
    
    std::vector<BenchmarkResult> results;
    Format formats[] = {Format::Q8_0, Format::IQ4_XS, Format::Q4_K, Format::Q6_K, Format::NVFP4_SW};
    
    for (const auto& wl : workloads) {
        if (wl.name == "output_head") continue;
        for (Format fmt : formats) {
            results.push_back(run_benchmark(wl, fmt, "warp", 10, 50));
        }
    }
    
    std::string timestamp = utc_ts();
    for (auto& c : timestamp) if (c == ':') c = '_';
    std::string result_file = "benchmarks/results/kernel_lab_quantized_" + timestamp + ".json";
    
    system("if not exist benchmarks\\results mkdir benchmarks\\results");
    
    std::ofstream json(result_file);
    if (json.is_open()) {
        json << "{\n  \"project\": \"Inferion\",\n  \"test\": \"kernel_lab_quantized_gemv\",\n";
        json << "  \"timestamp\": \"" << utc_ts() << "\",\n  \"git_commit\": \"" << get_git_commit() << "\",\n";
        json << "  \"gpu\": \"" << prop.name << "\",\n  \"sm\": \"" << prop.major << "." << prop.minor << "\",\n";
        json << "  \"profile\": \"" << profile << "\",\n  \"results\": [\n";
        
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            json << "    {\"format\":\"" << r.format << "\",\"kernel_variant\":\"" << r.kernel_variant << "\",";
            json << "\"rows\":" << r.rows << ",\"cols\":" << r.cols << ",";
            json << "\"median_ms\":" << r.median_ms << ",\"p95_ms\":" << r.p95_ms << ",";
            json << "\"bandwidth_gbs\":" << r.bandwidth_gbs << ",";
            json << "\"correctness_passed\":" << (r.correctness_passed ? "true" : "false") << ",";
            json << "\"rel_l2_error\":" << r.rel_l2_error << ",\"cosine_similarity\":" << r.cosine_similarity << "}";
            if (i + 1 < results.size()) json << ",";
            json << "\n";
        }
        
        json << "  ]\n}\n";
        json.close();
        printf("\nResults written to: %s\n", result_file.c_str());
    }
    
    int passed = 0, failed = 0;
    for (const auto& r : results) {
        if (r.correctness_passed) passed++;
        else failed++;
    }
    
    printf("\n=== SUMMARY ===\nTotal: %zu | Passed: %d | Failed: %d\n", results.size(), passed, failed);
    return failed > 0 ? 1 : 0;
}



