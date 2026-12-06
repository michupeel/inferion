// Inferion Kernel Lab � Quantized GEMV Benchmark for SM86
#include "inferion/kernels/model_workloads.h"
#include "inferion/kernels/half_dot_product.h"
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
    std::string workload, format, kernel_variant;
    int rows, cols;
    double median_ms, p95_ms, bandwidth_gbs;
    bool correctness_passed;
    HalfOutputComparison comparison;
};

BenchmarkResult run_benchmark(const Workload& workload, Format format, const std::string& kernel_variant, int warmup_iters, int measure_iters) {
    BenchmarkResult result;
    result.workload = workload.name;
    result.format = format_name(format);
    result.kernel_variant = kernel_variant;
    result.rows = workload.rows;
    result.cols = workload.cols;
    
    printf("\n%s [%s/%s] (%dx%d)\n", workload.name.c_str(), format_name(format), kernel_variant.c_str(), workload.rows, workload.cols);
    
    auto qw = generate_quantized_weights(format, workload.rows, workload.cols);
    auto W_cpu = cpu_dequantize(qw);
    
    auto x_host = generate_fixture_input(workload.cols);

    std::vector<double> abs_products;
    const auto ref_output = cpu_reference_gemv(W_cpu, x_host, workload.rows, workload.cols, &abs_products);
    
    void *dW, *dx, *dy;
    size_t weight_bytes = qw.data.size();
    size_t input_bytes = workload.cols * sizeof(half);
    size_t output_bytes = workload.rows * sizeof(half);
    
    INFERION_CUDA_CHECK(cudaMalloc(&dW, weight_bytes));
    INFERION_CUDA_CHECK(cudaMalloc(&dx, input_bytes));
    INFERION_CUDA_CHECK(cudaMalloc(&dy, output_bytes));
    
    INFERION_CUDA_CHECK(cudaMemcpy(dW, qw.data.data(), weight_bytes, cudaMemcpyHostToDevice));
    INFERION_CUDA_CHECK(cudaMemcpy(dx, x_host.data(), input_bytes, cudaMemcpyHostToDevice));
    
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
    
    result.comparison = compare_half_dot_products(ref_output, abs_products, y_float,
        quantized_fp32_roundings(format, workload.cols, kernel_variant == "warp"), workload.cols);
    result.correctness_passed = result.comparison.passed();
    const auto& high = result.comparison.high_precision;
    const auto& rounded = result.comparison.rounded_reference;

    printf("  Median: %.3f ms | P95: %.3f ms | BW: %.1f GB/s\n", result.median_ms, result.p95_ms, result.bandwidth_gbs);
    printf("  Correctness: %s | FP64 max=%.8g mean=%.8g L2=%.8g | rounded max=%.8g mean=%.8g L2=%.8g\n",
           result.correctness_passed ? "PASS" : "FAIL", high.max_abs_error, high.mean_abs_error, high.relative_l2_error,
           rounded.max_abs_error, rounded.mean_abs_error, rounded.relative_l2_error);
    printf("  Exact FP16: %zu/%d | outside roundoff bound: %zu | NaN: %d | Inf: %d | previous gate: %s\n",
           result.comparison.exact_half_matches, workload.rows, result.comparison.outside_roundoff_bound,
           high.nan_count, high.inf_count, diagnose_gate_failure(high, get_tolerance(result.format)).c_str());

    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
    
    return result;
}

// Reproduce the error due solely to the output store, with the real benchmark fixtures.
int audit_fp16_rounding(const std::vector<Workload>& workloads) {
    int legacy_pass = 0, total = 0;
    bool passed = true;
    for (const auto& workload : workloads) {
        const auto input = generate_fixture_input(workload.cols);
        for (auto format : quantized_formats) {
            std::vector<double> abs_products;
            const auto fixture = generate_quantized_weights(format, workload.rows, workload.cols);
            const auto reference = cpu_reference_gemv(cpu_dequantize(fixture), input, workload.rows,
                                                       workload.cols, &abs_products);
            std::vector<float> rounded;
            rounded.reserve(reference.size());
            for (double value : reference) rounded.push_back(round_to_binary16(value));
            const auto compare = compare_half_dot_products(reference, abs_products, rounded,
                quantized_fp32_roundings(format, workload.cols, true), workload.cols);
            const auto legacy = get_tolerance(format_name(format));
            legacy_pass += passes_gate(compare.high_precision, legacy);
            ++total;
            passed &= compare.passed();
            printf("%s %s: FP16 rounding %s, L2=%.12g; previous gate: %s\n", workload.name.c_str(),
                   format_name(format), compare.passed() ? "PASS" : "FAIL", compare.high_precision.relative_l2_error,
                   diagnose_gate_failure(compare.high_precision, legacy).c_str());
        }
    }
    printf("Previous gate: %d/%d passed on exact FP16-rounded outputs\n", legacy_pass, total);
    return passed ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--write-fixtures") {
        return write_fixture_bytes(argv[2]) ? 0 : 1;
    }

    printf("=== Inferion Quantized GEMV Benchmark ===\n");
    printf("Git commit: %s\n", get_git_commit().c_str());
    
    std::string profile = "standard";
    int device_id = 0;
    bool cpu_rounding_audit = false;
    
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--profile" && i + 1 < argc) profile = argv[++i];
        else if (arg == "--device" && i + 1 < argc) device_id = atoi(argv[++i]);
        else if (arg == "--cpu-rounding-audit") cpu_rounding_audit = true;
        else {
            fprintf(stderr, "Usage: %s [--profile quick|standard|thorough] [--device N] [--cpu-rounding-audit]\n", argv[0]);
            return 2;
        }
    }
    if (profile != "quick" && profile != "standard" && profile != "thorough") return 2;
    const auto workloads = get_gemv_workloads_for_profile(profile);
    if (cpu_rounding_audit) return audit_fp16_rounding(workloads);
    
    INFERION_CUDA_CHECK(cudaSetDevice(device_id));
    
    cudaDeviceProp prop;
    INFERION_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    printf("Device %d: %s (SM%d%d)\n", device_id, prop.name, prop.major, prop.minor);
    
    printf("Workloads: %zu | Profile: %s\n", workloads.size(), profile.c_str());
    
    std::vector<BenchmarkResult> results;
    
    for (const auto& wl : workloads) {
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
            json << "    {\"workload\":\"" << r.workload << "\",\"tokens\":1,\"format\":\"" << r.format << "\",\"kernel_variant\":\"" << r.kernel_variant << "\",";
            json << "\"rows\":" << r.rows << ",\"cols\":" << r.cols << ",";
            json << "\"median_ms\":" << r.median_ms << ",\"p95_ms\":" << r.p95_ms << ",";
            json << "\"bandwidth_gbs\":" << r.bandwidth_gbs << ",";
            json << "\"correctness_passed\":" << (r.correctness_passed ? "true" : "false") << ",";
            const auto& high = r.comparison.high_precision;
            const auto& rounded = r.comparison.rounded_reference;
            json << "\"rel_l2_error\":" << high.relative_l2_error << ",\"cosine_similarity\":" << high.cosine_similarity
                 << ",\"max_abs_error\":" << high.max_abs_error << ",\"mean_abs_error\":" << high.mean_abs_error
                 << ",\"rounded_rel_l2_error\":" << rounded.relative_l2_error << ",\"rounded_max_abs_error\":" << rounded.max_abs_error
                 << ",\"rounded_mean_abs_error\":" << rounded.mean_abs_error
                 << ",\"exact_half_matches\":" << r.comparison.exact_half_matches
                 << ",\"outside_roundoff_bound\":" << r.comparison.outside_roundoff_bound
                 << ",\"nan_count\":" << high.nan_count << ",\"inf_count\":" << high.inf_count << "}";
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



