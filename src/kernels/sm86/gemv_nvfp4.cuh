// Inferion Kernel Lab — NVFP4 quantized GEMV kernel for SM86
// Format: 64 weights per block using E2M1 4-bit float codes with UE4M3 sub-block scales
// Block layout: [d: uint8 x 4 (UE4M3)][qs: uint8 x 32 (packed E2M1)] = 36 bytes per 64 weights
// Source: GGML NVFP4 specification (MIT license)
// Reference: ggml-org/llama.cpp ggml/src/ggml-common.h line 221-227, ggml-quants.c line 589-612
#pragma once

#include "ggml_quant_types.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inferion::kernels {

// CPU reference dequantization for NVFP4
// Matches upstream: dequantize_row_nvfp4 in ggml-quants.c line 589-612
// Uses kvalues_fp4 (E2M1 doubled) and UE4M3 sub-block scales
inline void dequantize_nvfp4_cpu(const block_nvfp4* blocks, float* output, int num_blocks) {
    for (int b = 0; b < num_blocks; ++b) {
        // Process 4 sub-blocks of 16 weights each
        for (int s = 0; s < QK_NVFP4 / QK_NVFP4_SUB; ++s) {
            const float d = ue4m3_to_fp32(blocks[b].d[s]);
            const uint8_t* qs_sub = blocks[b].qs + s * (QK_NVFP4_SUB / 2);

            for (int j = 0; j < QK_NVFP4_SUB / 2; ++j) {
                const int8_t v0 = e2m1_doubled_value(qs_sub[j] & 0x0F);
                const int8_t v1 = e2m1_doubled_value(qs_sub[j] >> 4);
                output[b * QK_NVFP4 + s * QK_NVFP4_SUB + j] = v0 * d;
                output[b * QK_NVFP4 + s * QK_NVFP4_SUB + j + QK_NVFP4_SUB / 2] = v1 * d;
            }
        }
    }
}

// Device kernels and launchers below require nvcc; skip them when this header
// is included from plain C++ translation units (CPU-only tests) by defining
// INFERION_CPU_ONLY_KERNELS.
#ifndef INFERION_CPU_ONLY_KERNELS

__global__ void gemv_nvfp4_unfused(const block_nvfp4* __restrict__ W, const half* __restrict__ x, half* __restrict__ y, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    int nb = (cols + QK_NVFP4 - 1) / QK_NVFP4;
    const block_nvfp4* wr = W + (size_t)row * nb;

    for (int b = 0; b < nb; ++b) {
        int bc = b * QK_NVFP4;
        for (int s = 0; s < 4 && s * QK_NVFP4_SUB < min(QK_NVFP4, cols - bc); ++s) {
            float d = ue4m3_to_fp32(wr[b].d[s]);
            const uint8_t* qs_sub = wr[b].qs + s * (QK_NVFP4_SUB / 2);

            for (int j = 0; j < QK_NVFP4_SUB / 2; ++j) {
                int c0 = bc + s * QK_NVFP4_SUB + j;
                int c1 = c0 + QK_NVFP4_SUB / 2;
                if (c0 < cols) sum += e2m1_doubled_value(qs_sub[j] & 0x0F) * d * __half2float(x[c0]);
                if (c1 < cols) sum += e2m1_doubled_value(qs_sub[j] >> 4) * d * __half2float(x[c1]);
            }
        }
    }
    y[row] = __float2half(sum);
}

template <int TPR>
__global__ void gemv_nvfp4_warp(const block_nvfp4* __restrict__ W, const half* __restrict__ x, half* __restrict__ y, int rows, int cols) {
    int wid = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (wid >= rows) return;
    int nb = (cols + QK_NVFP4 - 1) / QK_NVFP4;
    const block_nvfp4* wr = W + (size_t)wid * nb;
    float ps = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        int bc = b * QK_NVFP4;
        for (int s = 0; s < 4 && s * QK_NVFP4_SUB < min(QK_NVFP4, cols - bc); ++s) {
            float d = ue4m3_to_fp32(wr[b].d[s]);
            const uint8_t* qs_sub = wr[b].qs + s * (QK_NVFP4_SUB / 2);

            for (int j = 0; j < QK_NVFP4_SUB / 2; ++j) {
                int c0 = bc + s * QK_NVFP4_SUB + j;
                int c1 = c0 + QK_NVFP4_SUB / 2;
                if (c0 < cols) ps += e2m1_doubled_value(qs_sub[j] & 0x0F) * d * __half2float(x[c0]);
                if (c1 < cols) ps += e2m1_doubled_value(qs_sub[j] >> 4) * d * __half2float(x[c1]);
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) ps += __shfl_down_sync(0xffffffff, ps, off);
    if (lane == 0) y[wid] = __float2half(ps);
}

inline void launch_gemv_nvfp4_unfused(const block_nvfp4* dW, const half* dx, half* dy, int rows, int cols, cudaStream_t s=0) {
    gemv_nvfp4_unfused<<<(rows+255)/256, 256, 0, s>>>(dW, dx, dy, rows, cols);
}

inline void launch_gemv_nvfp4_warp(const block_nvfp4* dW, const half* dx, half* dy, int rows, int cols, cudaStream_t s=0) {
    gemv_nvfp4_warp<32><<<(rows+7)/8, 256, 0, s>>>(dW, dx, dy, rows, cols);
}

#endif  // INFERION_CPU_ONLY_KERNELS

}  // namespace inferion::kernels
