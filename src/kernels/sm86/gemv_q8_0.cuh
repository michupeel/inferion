// Inferion Kernel Lab — Q8_0 quantized GEMV kernel for SM86
// Format: 32 weights per block, each weight is int8, with one FP16 scale per block
// Block layout: [d: half][qs: int8 x 32] = 2 + 32 = 34 bytes per 32 weights
// Source: GGML Q8_0 specification (MIT license)
// Reference: ggml-org/llama.cpp ggml/src/ggml-common.h, ggml-quants.c
#pragma once

#include "ggml_quant_types.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inferion::kernels {

// ============================================================================
// CPU reference dequantization for Q8_0
// Matches upstream: dequantize_row_q8_0 in ggml-quants.c line 553-567
// Equation: y[i*QK8_0 + j] = qs[j] * d
// ============================================================================
inline void dequantize_q8_0_cpu(
    const block_q8_0* blocks,
    float* output,
    int num_blocks) {

    for (int b = 0; b < num_blocks; ++b) {
        const float d = INFERION_FP16_TO_FP32(blocks[b].d);

        for (int j = 0; j < QK8_0; ++j) {
            output[b * QK8_0 + j] = static_cast<float>(blocks[b].qs[j]) * d;
        }
    }
}

// ============================================================================
// CUDA kernel: unfused dequantization followed by GEMV
// One thread per output row
// ============================================================================
#ifndef INFERION_CPU_ONLY_KERNELS
__global__ void gemv_q8_0_unfused(
    const block_q8_0* __restrict__ W_blocks,
    const half* __restrict__ x,
    half* __restrict__ y,
    int rows, int cols) {

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float sum = 0.0f;
    int num_blocks = (cols + QK8_0 - 1) / QK8_0;
    const block_q8_0* w_row = W_blocks + (size_t)row * num_blocks;

    for (int b = 0; b < num_blocks; ++b) {
        float d = INFERION_FP16_TO_FP32(w_row[b].d);
        int base_col = b * QK8_0;
        int limit = min(QK8_0, cols - base_col);

        for (int i = 0; i < limit; ++i) {
            float w_val = static_cast<float>(w_row[b].qs[i]) * d;
            float x_val = __half2float(x[base_col + i]);
            sum += w_val * x_val;
        }
    }

    y[row] = __float2half(sum);
}

// ============================================================================
// CUDA kernel: warp-reduction variant
// Each warp computes one output element via strided access + reduction
// ============================================================================
template <int THREADS_PER_ROW>
__global__ void gemv_q8_0_warp(
    const block_q8_0* __restrict__ W_blocks,
    const half* __restrict__ x,
    half* __restrict__ y,
    int rows, int cols) {

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    if (warp_id >= rows) return;

    int num_blocks = (cols + QK8_0 - 1) / QK8_0;
    const block_q8_0* w_row = W_blocks + (size_t)warp_id * num_blocks;
    float partial_sum = 0.0f;

    // Each lane processes a strided subset of blocks
    for (int b = lane; b < num_blocks; b += 32) {
        float d = INFERION_FP16_TO_FP32(w_row[b].d);
        int base_col = b * QK8_0;
        int limit = min(QK8_0, cols - base_col);

        for (int i = 0; i < limit; ++i) {
            float w_val = static_cast<float>(w_row[b].qs[i]) * d;
            float x_val = __half2float(x[base_col + i]);
            partial_sum += w_val * x_val;
        }
    }

    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial_sum += __shfl_down_sync(0xffffffff, partial_sum, offset);
    }

    if (lane == 0) {
        y[warp_id] = __float2half(partial_sum);
    }
}

// ============================================================================
// Launcher functions
// ============================================================================
inline void launch_gemv_q8_0_unfused(
    const block_q8_0* d_W, const half* d_x, half* d_y,
    int rows, int cols, cudaStream_t stream = 0) {

    int threads = 256;
    int blocks = (rows + threads - 1) / threads;
    gemv_q8_0_unfused<<<blocks, threads, 0, stream>>>(d_W, d_x, d_y, rows, cols);
}

inline void launch_gemv_q8_0_warp(
    const block_q8_0* d_W, const half* d_x, half* d_y,
    int rows, int cols, cudaStream_t stream = 0) {

    int warps_per_block = 8;  // 256 threads per block
    int threads = warps_per_block * 32;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    gemv_q8_0_warp<32><<<blocks, threads, 0, stream>>>(d_W, d_x, d_y, rows, cols);
}

#endif  // INFERION_CPU_ONLY_KERNELS

}  // namespace inferion::kernels
