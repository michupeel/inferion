// Inferion Kernel Lab — GGML-compatible quantization type definitions
// Reference: ggml-org/llama.cpp ggml/src/ggml-common.h
// Pinned from Strata/engine/third_party/strata-ggml (commit 4058aa782)
// License: MIT (GGML) — see THIRD_PARTY_NOTICES.md
#pragma once

#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>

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

#pragma pack(push, 1)

struct block_q8_0 {
    half d;
    int8_t qs[QK8_0];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be exactly 34 bytes");

struct block_q4_K {
    half d;
    half dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be exactly 144 bytes");

struct block_q6_K {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t scales[QK_K / 16];
    half d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be exactly 210 bytes");

struct block_iq4_xs {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[QK_K / 64];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs must be exactly 136 bytes");

struct block_nvfp4 {
    uint8_t d[QK_NVFP4 / QK_NVFP4_SUB];
    uint8_t qs[QK_NVFP4 / 2];
};
static_assert(sizeof(block_nvfp4) == 36, "block_nvfp4 must be exactly 36 bytes");

#pragma pack(pop)

// ============================================================================
// Lookup tables from GGML
// ============================================================================

#ifdef __CUDACC__
__device__ __constant__ int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __constant__ int8_t kvalues_fp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};
#else
static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

static const int8_t kvalues_fp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};
#endif

// ============================================================================
// Helper functions from GGML
// ============================================================================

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
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

#ifdef __CUDACC__
#define INFERION_FP16_TO_FP32 __half2float
#else
inline float INFERION_FP16_TO_FP32(half h) {
    uint16_t bits = *reinterpret_cast<uint16_t*>(&h);
    uint32_t sign = (bits >> 15) & 1;
    int exp = (bits >> 10) & 0x1F;
    uint32_t mant = bits & 0x3FF;
    
    uint32_t result;
    if (exp == 0) {
        if (mant == 0) {
            result = sign << 31;
        } else {
            while (!(mant & 0x400)) { mant <<= 1; exp--; }
            exp++;
            mant &= ~0x400;
            result = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        result = (sign << 31) | (0xFF << 23) | (mant << 13);
    } else {
        result = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    
    float f;
    memcpy(&f, &result, sizeof(f));
    return f;
}
#endif

}  // namespace inferion::kernels
