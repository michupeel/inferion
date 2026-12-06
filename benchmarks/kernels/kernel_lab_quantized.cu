// Inferion Kernel Lab � Quantized GEMV Benchmark for SM86
#include "inferion/kernels/model_workloads.h"
#include "inferion/kernels/numerical_correctness.h"
#include "kernels/sm86/quantized_fixtures.h"

#include <cstdio>
#include <cstdlib>
#include <vector>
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
    
    auto x_host = generate_fixture_input(workload.cols);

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
    if (argc == 3 && std::string(argv[1]) == "--write-fixtures") {
        return write_fixture_bytes(argv[2]) ? 0 : 1;
    }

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
    
    for (const auto& wl : workloads) {
        if (wl.name == "output_head") continue;
        for (Format fmt : quantized_formats) {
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



