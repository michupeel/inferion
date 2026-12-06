// Inferion Kernel Lab — Benchmark harness implementation
#include "inferion/kernels/bench_harness.h"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <numeric>

namespace inferion::kernels {

GpuStatus query_gpu_status(int device_id) {
    GpuStatus status;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return status;

    size_t free_mem, total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);
    status.vram_total_bytes = total_mem;
    status.vram_used_bytes = total_mem - free_mem;

    // Try NVML for temperature/power (requires linking nvml)
    // Fallback: use nvidia-smi via popen if available
    // For now, return what we have from CUDA runtime
    return status;
}

std::string utc_timestamp() {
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

MeasurementStats compute_stats(const std::vector<double>& measurements) {
    MeasurementStats stats{};
    if (measurements.empty()) {
        return stats;
    }

    // Sort for percentile and median calculation
    std::vector<double> sorted = measurements;
    std::sort(sorted.begin(), sorted.end());

    size_t n = sorted.size();
    
    // Min and max
    stats.min_val = sorted.front();
    stats.max_val = sorted.back();
    
    // Median (50th percentile)
    if (n % 2 == 0) {
        stats.median = (sorted[n/2 - 1] + sorted[n/2]) / 2.0;
    } else {
        stats.median = sorted[n/2];
    }
    
    // P95 (95th percentile)
    size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * n)) - 1;
    if (p95_idx >= n) p95_idx = n - 1;
    stats.p95 = sorted[p95_idx];
    
    // Standard deviation
    double mean = std::accumulate(sorted.begin(), sorted.end(), 0.0) / n;
    double sq_sum = 0.0;
    for (double val : sorted) {
        double diff = val - mean;
        sq_sum += diff * diff;
    }
    stats.std_dev = std::sqrt(sq_sum / n);
    
    return stats;
}

}  // namespace inferion::kernels