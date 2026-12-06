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

// Q8_0
constexpr int QK8_0 = 32;

// NVFP4
constexpr int QK_NVFP4 = 64;
constexpr int QK_NVFP4_SUB = 16;

// IQ4_XS
constexpr int QK4_NL = 32;

// ============================================================================
// GGML-compatible block structures (serialized format)
// These MUST match the exact byte layout of upstream GGML.
// Note: Using #pragma pack(1) to ensure no padding, matching GGML's serialized format.
// The upstream uses natural alignment but serializes without padding in GGUF files.
// ============================================================================

#pragma pack(push, 1)

// Q8_0: 34 bytes per 32 weights
// Layout: [d: half][qs: int8 x 32]
struct block_q8_0 {
    half d;           // 2 bytes - delta (scale)
    int8_t qs[QK8_0]; // 32 bytes - signed 8-bit quantized values
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be exactly 34 bytes");

// Q4_K: 144 bytes per 256 weights
// Layout: [d: half][dmin: half][scales: uint8 x 12][qs: uint8 x 128]
struct block_q4_K {
    half d;                    // 2 bytes - super-block scale
    half dmin;                 // 2 bytes - super-block min offset
    uint8_t scales[K_SCALE_SIZE]; // 12 bytes - sub-block scales (6-bit packed)
    uint8_t qs[QK_K / 2];     // 128 bytes - 4-bit quantized values (2 per byte)
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be exactly 144 bytes");

// Q6_K: 210 bytes per 256 weights
// Layout: [ql: uint8 x 128][qh: uint8 x 64][scales: int8 x 16][d: half]
struct block_q6_K {
    uint8_t ql[QK_K / 2];      // 128 bytes - lower 4 bits of each weight
    uint8_t qh[QK_K / 4];      // 64 bytes - upper 2 bits (packed)
    int8_t scales[QK_K / 16];  // 16 bytes - sub-block scales (int8, multiplied by d)
    half d;                     // 2 bytes - super-block scale
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be exactly 210 bytes");

// IQ4_XS: 136 bytes per 256 weights
// Layout: [d: half][scales_h: uint16_t][scales_l: uint8 x 4][qs: uint8 x 128]
struct block_iq4_xs {
    half d;                       // 2 bytes - super-block scale
    uint16_t scales_h;            // 2 bytes - high bits of sub-block scales (packed)
    uint8_t scales_l[QK_K / 64]; // 4 bytes - low bits of sub-block scales
    uint8_t qs[QK_K / 2];        // 128 bytes - 4-bit codes using kvalues_iq4nl lookup
};
static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs must be exactly 136 bytes");

// NVFP4: 36 bytes per 64 weights
// Layout: [d: uint8 x 4 (UE4M3 scales)][qs: uint8 x 32 (packed E2M1)]
struct block_nvfp4 {
    uint8_t d[QK_NVFP4 / QK_NVFP4_SUB]; // 4 bytes - UE4M3 per-sub-block scales
    uint8_t qs[QK_NVFP4 / 2];           // 32 bytes - packed 4-bit E2M1 values
};
static_assert(sizeof(block_nvfp4) == 36, "block_nvfp4 must be exactly 36 bytes");

#pragma pack(pop)

// ============================================================================
// Lookup tables from GGML (ggml-common.h IMPL section)
// ============================================================================

// kvalues_iq4nl: non-linear quantization values for IQ4_XS/IQ4_NL
// Source: ggml-common.h line 1120-1122
inline constexpr int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

// kvalues_fp4 (a.k.a. kvalues_mxfp4): E2M1 values doubled for integer arithmetic
// Source: ggml-common.h line 1126-1128
// Used by both MXFP4 and NVFP4 formats
inline constexpr int8_t kvalues_fp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

// ============================================================================
// Helper functions from GGML
// ============================================================================

// Decode UE4M3 (unsigned E4M3) byte to float scale
// Source: ggml-impl.h line 514-527
// Returns value * 0.5 to match kvalues_mxfp4 convention
inline float ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7F) {
        return 0.0f;
    }
    int exp = (x >> 3) & 0xF;
    int man = x & 0x7;
    float raw;
    if (exp == 0) {
        // Subnormal: value = man * 2^-9
        raw = ldexpf(static_cast<float>(man), -9);
    } else {
        // Normal: value = (1 + man/8) * 2^(exp-7)
        raw = ldexpf(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    }
    return raw * 0.5f;  // Scale by 0.5 for kvalues convention
}

// Decode K-quant sub-block scales and mins (Q4_K, Q5_K)
// Source: ggml-quants.c line 880-887
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// FP16 to FP32 conversion helper
// Use __half2float directly in device code, or provide host fallback
#ifdef __CUDACC__
#define INFERION_FP16_TO_FP32 __half2float
#else
inline float INFERION_FP16_TO_FP32(half h) {
    // Host-side FP16 to FP32 conversion (simplified for testing)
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