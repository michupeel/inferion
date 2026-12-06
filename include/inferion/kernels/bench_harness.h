// Inferion Kernel Lab — Benchmark harness types and utilities
#pragma once
#include <cuda_runtime.h>
#include <string>
#include <vector>
#include <chrono>
#include <functional>
#include <algorithm>
#include <numeric>

namespace inferion::kernels {

// Benchmark result schema version
constexpr const char* kBenchSchemaVersion = "1.0";

// Quantization format identifiers
enum class Format { FP16, BF16, Q8_0, Q4_K, Q6_K, IQ4_XS, NVFP4_SW };

inline const char* format_name(Format f) {
    switch (f) {
        case Format::FP16: return "FP16";
        case Format::BF16: return "BF16";
        case Format::Q8_0: return "Q8_0";
        case Format::Q4_K: return "Q4_K";
        case Format::Q6_K: return "Q6_K";
        case Format::IQ4_XS: return "IQ4_XS";
        case Format::NVFP4_SW: return "NVFP4_SW";
    }
    return "UNKNOWN";
}

// Bytes per element for each format (approximate, for memory traffic estimation)
inline float bytes_per_element(Format f) {
    switch (f) {
        case Format::FP16: return 2.0f;
        case Format::BF16: return 2.0f;
        case Format::Q8_0: return 1.125f;   // 32 weights + 4 byte scale = 36/32
        case Format::Q4_K: return 0.5625f;  // ~256 weights / (256/2 + overhead)
        case Format::Q6_K: return 0.84375f; // ~256 weights / (256*6/8 + overhead)
        case Format::IQ4_XS: return 0.5625f;
        case Format::NVFP4_SW: return 0.5f; // 4-bit codes + scales
    }
    return 0.0f;
}

// Timing result from a single kernel execution with detailed statistics
struct TimingResult {
    double cuda_event_ms = 0.0;     // CUDA event-based timing (GPU time)
    double host_wall_ms = 0.0;      // Host wall-clock time including launch overhead
    double effective_bandwidth_gbs = 0.0;  // Estimated memory bandwidth utilization
    
    // Detailed latency distribution
    std::vector<double> individual_measurements_ms;  // All raw measurements
    double median_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double p95_ms = 0.0;
    double std_dev_ms = 0.0;
    
    int repetitions = 0;
    int warmup_iterations = 0;
};

// Correctness check result with enhanced precision
struct CorrectnessResult {
    bool passed = false;
    double max_abs_error = 0.0;
    double mean_abs_error = 0.0;
    double relative_l2_error = 0.0;
    double cosine_similarity = 1.0;  // Full precision
    int nan_count = 0;
    int inf_count = 0;
    std::string failure_reason;
    
    // Error breakdown by source
    double input_quantization_error = 0.0;
    double weight_quantization_error = 0.0;
    double accumulation_error = 0.0;
};

// Cache condition for benchmarking
enum class CacheCondition { HOT, STREAMING };

inline const char* cache_condition_name(CacheCondition c) {
    switch (c) {
        case CacheCondition::HOT: return "hot";
        case CacheCondition::STREAMING: return "streaming";
    }
    return "unknown";
}

// Benchmark configuration
struct BenchConfig {
    Format format = Format::FP16;
    int32_t rows = 0, cols = 0, tokens = 1;
    int warmup_iterations = 10;
    int measure_iterations = 100;
    bool use_cuda_graph = false;
    std::string workload_name;
    std::string workload_origin;
    CacheCondition cache_condition = CacheCondition::HOT;
    
    // Optimization parameters (for sweep)
    int block_size = 256;
    int vec_width = 1;       // elements per thread load
    int unroll_factor = 1;
    int split_k = 1;
    int shared_mem_bytes = 0;
};

// Build and compiler metadata
struct BuildMetadata {
    std::string git_commit;
    std::string compiler_version;
    std::string cuda_version;
    std::string build_flags;
    std::string build_timestamp;
};

// Single benchmark record for JSON/CSV output with complete metadata
struct BenchRecord {
    // Schema versioning
    std::string schema_version = kBenchSchemaVersion;
    
    // Workload identification
    std::string workload_name;
    std::string format;
    int32_t rows, cols, tokens;
    std::string kernel_variant;  // e.g., "scalar", "vec2", "warp"
    
    // Timing and performance
    TimingResult timing;
    CorrectnessResult correctness;
    BenchConfig config;
    
    // Environment metadata
    std::string timestamp;       // ISO 8601 UTC
    BuildMetadata build;
    std::string gpu_name;
    std::string gpu_uuid;        // GPU UUID for multi-GPU identification
    int gpu_sm_major = 0, gpu_sm_minor = 0;
    double gpu_temp_c = 0.0;
    double gpu_power_w = 0.0;
    size_t vram_used_bytes = 0;
    
    // Numerical tolerance metadata
    double rel_l2_threshold = 0.0;
    double cosine_similarity_threshold = 0.0;
    
    // Cache and memory methodology
    std::string cache_methodology;  // Description of cache state
    size_t weight_buffer_bytes = 0;
    bool uses_streaming_rotation = false;
};

// CUDA error checking macro
#define INFERION_CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

// Get current GPU temperature and power via NVML or nvidia-smi fallback
struct GpuStatus {
    double temperature_c = 0.0;
    double power_w = 0.0;
    size_t vram_used_bytes = 0;
    size_t vram_total_bytes = 0;
};

GpuStatus query_gpu_status(int device_id = 0);

// Generate ISO 8601 timestamp
std::string utc_timestamp();

// Compute statistics from measurement vector
struct MeasurementStats {
    double median, min_val, max_val, p95, std_dev;
};

MeasurementStats compute_stats(const std::vector<double>& measurements);

}  // namespace inferion::kernels