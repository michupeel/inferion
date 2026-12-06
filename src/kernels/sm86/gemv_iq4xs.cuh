// Inferion Kernel Lab — IQ4_XS quantized GEMV kernel for SM86
// Format: 256 weights per superblock using non-linear 4-bit quantization
// Block layout: [d: half][scales_h: uint16_t][scales_l: uint8 x 4][qs: uint8 x 128] = 136 bytes
// Source: GGML IQ4_XS specification (MIT license)
// Reference: ggml-org/llama.cpp ggml/src/ggml-common.h line 454-460, ggml-quants.c line 2743-2764
#pragma once

#include "ggml_quant_types.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inferion::kernels {

// CPU reference dequantization for IQ4_XS (always available, host + device)
inline void dequantize_iq4xs_cpu(const block_iq4_xs* blocks, float* output, int num_blocks) {
    for (int b = 0; b < num_blocks; ++b) {
        const float d = INFERION_FP16_TO_FP32(blocks[b].d);
        const uint8_t* qs = blocks[b].qs;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const int ls = ((blocks[b].scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) |
                           (((blocks[b].scales_h >> 2 * ib) & 3) << 4);
            const float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) {
                output[b * QK_K + ib * 32 + j] = dl * kvalues_iq4nl[qs[j] & 0xf];
                output[b * QK_K + ib * 32 + j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
            }
        }
    }
}

// Device kernels and launchers below require nvcc; skip them when this header
// is included from plain C++ translation units (CPU-only tests) by defining
// INFERION_CPU_ONLY_KERNELS.
#ifndef INFERION_CPU_ONLY_KERNELS

__global__ void gemv_iq4xs_unfused(const block_iq4_xs* __restrict__ W, const half* __restrict__ x, half* __restrict__ y, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    int nb = (cols + QK_K - 1) / QK_K;
    const block_iq4_xs* wr = W + (size_t)row * nb;
    for (int b = 0; b < nb; ++b) {
        float d = INFERION_FP16_TO_FP32(wr[b].d);
        int bc = b * QK_K;
        const uint8_t* qs = wr[b].qs;
        for (int ib = 0; ib < 8 && ib * 32 < min(QK_K, cols - bc); ++ib) {
            int ls = ((wr[b].scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((wr[b].scales_h >> 2*ib) & 3) << 4);
            float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) {
                int c0 = bc + ib*32 + j, c1 = c0 + 16;
                if (c0 < cols) sum += dl * kvalues_iq4nl[qs[j] & 0xf] * __half2float(x[c0]);
                if (c1 < cols) sum += dl * kvalues_iq4nl[qs[j] >> 4] * __half2float(x[c1]);
            }
        }
    }
    y[row] = __float2half(sum);
}

template <int TPR>
__global__ void gemv_iq4xs_warp(const block_iq4_xs* __restrict__ W, const half* __restrict__ x, half* __restrict__ y, int rows, int cols) {
    int wid = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (wid >= rows) return;
    int nb = (cols + QK_K - 1) / QK_K;
    const block_iq4_xs* wr = W + (size_t)wid * nb;
    float ps = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        float d = INFERION_FP16_TO_FP32(wr[b].d);
        int bc = b * QK_K;
        const uint8_t* qs = wr[b].qs;
        for (int ib = 0; ib < 8 && ib*32 < min(QK_K, cols - bc); ++ib) {
            int ls = ((wr[b].scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((wr[b].scales_h >> 2*ib) & 3) << 4);
            float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) {
                int c0 = bc + ib*32 + j, c1 = c0 + 16;
                if (c0 < cols) ps += dl * kvalues_iq4nl[qs[j] & 0xf] * __half2float(x[c0]);
                if (c1 < cols) ps += dl * kvalues_iq4nl[qs[j] >> 4] * __half2float(x[c1]);
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) ps += __shfl_down_sync(0xffffffff, ps, off);
    if (lane == 0) y[wid] = __float2half(ps);
}

inline void launch_gemv_iq4xs_unfused(const block_iq4_xs* dW, const half* dx, half* dy, int rows, int cols, cudaStream_t s=0) {
    gemv_iq4xs_unfused<<<(rows+255)/256, 256, 0, s>>>(dW, dx, dy, rows, cols);
}

inline void launch_gemv_iq4xs_warp(const block_iq4_xs* dW, const half* dx, half* dy, int rows, int cols, cudaStream_t s=0) {
    gemv_iq4xs_warp<32><<<(rows+7)/8, 256, 0, s>>>(dW, dx, dy, rows, cols);
}

#endif  // INFERION_CPU_ONLY_KERNELS

}  // namespace inferion::kernels
