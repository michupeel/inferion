// Inferion Kernel Lab — Benchmark harness implementation
#include "inferion/kernels/bench_harness.h"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sstream>
#include <iomanip>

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

}  // namespace inferion::kernels