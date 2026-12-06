// Inferion Kernel Lab — GGML-compatible quantization type definitions
// Reference: ggml-org/llama.cpp ggml/src/ggml-common.h
// Pinned from Strata/engine/third_party/strata-ggml (commit 4058aa782)
// License: MIT (GGML) — see THIRD_PARTY_NOTICES.md
#pragma once

#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace inferion::kernels {

// ============================================================================
// Constants from GGML
// ============================================================================
constexpr int QK_K = 256;
constexpr int K_SCALE_SIZE = 12;
constexpr int QK8_0 = 32;
constexpr int QK_NVFP4 = 64;
constexpr int QK_NVFP4_SUB = 16;
constexpr int QK4_NL = 32;

// ============================================================================
// GGML-compatible block structures (serialized format)
// ============================================================================

static_assert(sizeof(half) == 2 && alignof(half) == 2);

struct block_q8_0 {
    half d;
    int8_t qs[QK8_0];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be exactly 34 bytes");
static_assert(alignof(block_q8_0) == 2 && offsetof(block_q8_0, d) == 0 &&
              offsetof(block_q8_0, qs) == 2);

// GGML also views the two scales as a single half2.
struct alignas(4) block_q4_K {
    half d;
    half dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be exactly 144 bytes");
static_assert(alignof(block_q4_K) == 4 && offsetof(block_q4_K, d) == 0 &&
              offsetof(block_q4_K, dmin) == 2 && offsetof(block_q4_K, scales) == 4 &&
              offsetof(block_q4_K, qs) == 16);

struct block_q6_K {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t scales[QK_K / 16];
    half d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be exactly 210 bytes");
static_assert(alignof(block_q6_K) == 2 && offsetof(block_q6_K, ql) == 0 &&
              offsetof(block_q6_K, qh) == 128 && offsetof(block_q6_K, scales) == 192 &&
              offsetof(block_q6_K, d) == 208);

struct block_iq4_xs {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[QK_K / 64];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs must be exactly 136 bytes");
static_assert(alignof(block_iq4_xs) == 2 && offsetof(block_iq4_xs, d) == 0 &&
              offsetof(block_iq4_xs, scales_h) == 2 && offsetof(block_iq4_xs, scales_l) == 4 &&
              offsetof(block_iq4_xs, qs) == 8);

struct block_nvfp4 {
    uint8_t d[QK_NVFP4 / QK_NVFP4_SUB];
    uint8_t qs[QK_NVFP4 / 2];
};
static_assert(sizeof(block_nvfp4) == 36, "block_nvfp4 must be exactly 36 bytes");
static_assert(alignof(block_nvfp4) == 1 && offsetof(block_nvfp4, d) == 0 &&
              offsetof(block_nvfp4, qs) == 4);

// ============================================================================
// Lookup tables from GGML
// ============================================================================

struct QuantizationCodebooks {
    int8_t iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
        1, 13, 25, 38, 53, 69, 89, 113
    };
    int8_t fp4[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
};

inline constexpr QuantizationCodebooks host_codebooks{};
inline constexpr auto& kvalues_iq4nl = host_codebooks.iq4nl;
inline constexpr auto& kvalues_fp4 = host_codebooks.fp4;

#ifdef __CUDACC__
static __device__ __constant__ QuantizationCodebooks device_codebooks{};
#endif

// NVCC compiles host code too. Select storage by execution space.
static __device__ __host__ inline int8_t iq4nl_value(uint8_t code) {
#ifdef __CUDA_ARCH__
    return device_codebooks.iq4nl[code];
#else
    return kvalues_iq4nl[code];
#endif
}

static __device__ __host__ inline int8_t e2m1_doubled_value(uint8_t code) {
#ifdef __CUDA_ARCH__
    return device_codebooks.fp4[code];
#else
    return kvalues_fp4[code];
#endif
}

// ============================================================================
// Helper functions from GGML
// ============================================================================

// Half the UE4M3 scale to compensate for the doubled E2M1 table.
__device__ __host__ inline float ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7F) {
        return 0.0f;
    }
    int exp = (x >> 3) & 0xF;
    int man = x & 0x7;
    float raw;
    if (exp == 0) {
        raw = ldexpf(static_cast<float>(man), -9);
    } else {
        raw = ldexpf(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    }
    return raw * 0.5f;
}

__device__ __host__ inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __host__ inline int iq4xs_scale(const block_iq4_xs& block, int subgroup) {
    const int low = (block.scales_l[subgroup / 2] >> (4 * (subgroup % 2))) & 0xf;
    const int high = (block.scales_h >> (2 * subgroup)) & 3;
    return (low | (high << 4)) - 32;
}

__device__ __host__ inline float INFERION_FP16_TO_FP32(half h) {
    return __half2float(h);
}

}  // namespace inferion::kernels
