// Inferion Kernel Lab — Q4_K quantized GEMV kernel for SM86
// Format: 256 weights per superblock with hierarchical scaling (K-quants)
// Block layout: [d: half][dmin: half][scales: uint8 x 12][qs: uint8 x 128] = 144 bytes
// Source: GGML Q4_K specification (MIT license)
// Reference: ggml-org/llama.cpp ggml/src/ggml-quants.c dequantize_row_q4_K
#pragma once

#include "ggml_quant_types.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inferion::kernels {

// CPU reference dequantization for Q4_K
// Implements the exact algorithm from GGML's dequantize_row_q4_K function
inline void dequantize_q4k_cpu(const block_q4_K* blocks, float* output, int num_blocks) {
    for (int b = 0; b < num_blocks; ++b) {
        const block_q4_K& block = blocks[b];
        
        const float d = INFERION_FP16_TO_FP32(block.d);
        const float min = INFERION_FP16_TO_FP32(block.dmin);
        
        const uint8_t* q = block.qs;
        int is = 0;  // scales index
        
        // Process in groups of 64 weights (j = 0, 64, 128, 192)
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            
            get_scale_min_k4(is + 0, block.scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            
            get_scale_min_k4(is + 1, block.scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            
            // First 32 weights: low nibbles with scale d1 and offset m1
            for (int l = 0; l < 32; ++l) {
                output[b * QK_K + j + l] = d1 * (q[l] & 0xF) - m1;
            }
            
            // Next 32 weights: high nibbles with scale d2 and offset m2
            for (int l = 0; l < 32; ++l) {
                output[b * QK_K + j + l + 32] = d2 * (q[l] >> 4) - m2;
            }
            
            q += 32;   // Advance to next 32 bytes of quantized data
            is += 2;   // Advance by 2 in scales array
        }
    }
}

// CUDA kernel: unfused dequantization followed by GEMV
#ifndef INFERION_CPU_ONLY_KERNELS
__global__ void gemv_q4k_unfused(
    const block_q4_K* __restrict__ W,
    const half* __restrict__ x,
    half* __restrict__ y,
    int rows, int cols) {
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    
    float sum = 0.0f;
    const int nb = (cols + QK_K - 1) / QK_K;
    const block_q4_K* wr = W + (size_t)row * nb;
    
    for (int b = 0; b < nb; ++b) {
        const float d = INFERION_FP16_TO_FP32(wr[b].d);
        const float min_val = INFERION_FP16_TO_FP32(wr[b].dmin);
        
        int bc = b * QK_K;
        const uint8_t* q = wr[b].qs;
        int is = 0;
        
        // Process in groups of 64 weights
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            
            get_scale_min_k4(is + 0, wr[b].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min_val * m;
            
            get_scale_min_k4(is + 1, wr[b].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min_val * m;
            
            // First 32 weights: low nibbles
            for (int l = 0; l < 32; ++l) {
                int c = bc + j + l;
                if (c < cols) {
                    sum += (d1 * (q[l] & 0xF) - m1) * __half2float(x[c]);
                }
            }
            
            // Next 32 weights: high nibbles
            for (int l = 0; l < 32; ++l) {
                int c = bc + j + l + 32;
                if (c < cols) {
                    sum += (d2 * (q[l] >> 4) - m2) * __half2float(x[c]);
                }
            }
            
            q += 32;
            is += 2;
        }
    }
    
    y[row] = __float2half(sum);
}

// Warp-reduction variant
template <int TPR>
__global__ void gemv_q4k_warp(
    const block_q4_K* __restrict__ W,
    const half* __restrict__ x,
    half* __restrict__ y,
    int rows, int cols) {
    
    int wid = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    
    if (wid >= rows) return;
    
    const int nb = (cols + QK_K - 1) / QK_K;
    const block_q4_K* wr = W + (size_t)wid * nb;
    
    float ps = 0.0f;
    
    // Each lane processes different blocks
    for (int b = lane; b < nb; b += 32) {
        const float d = INFERION_FP16_TO_FP32(wr[b].d);
        const float min_val = INFERION_FP16_TO_FP32(wr[b].dmin);
        
        int bc = b * QK_K;
        const uint8_t* q = wr[b].qs;
        int is = 0;
        
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            
            get_scale_min_k4(is + 0, wr[b].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min_val * m;
            
            get_scale_min_k4(is + 1, wr[b].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min_val * m;
            
            for (int l = 0; l < 32; ++l) {
                int c = bc + j + l;
                if (c < cols) {
                    ps += (d1 * (q[l] & 0xF) - m1) * __half2float(x[c]);
                }
            }
            
            for (int l = 0; l < 32; ++l) {
                int c = bc + j + l + 32;
                if (c < cols) {
                    ps += (d2 * (q[l] >> 4) - m2) * __half2float(x[c]);
                }
            }
            
            q += 32;
            is += 2;
        }
    }
    
    // Warp reduction
    for (int off = 16; off > 0; off >>= 1) {
        ps += __shfl_down_sync(0xffffffff, ps, off);
    }
    
    if (lane == 0) {
        y[wid] = __float2half(ps);
    }
}

// Launcher functions
inline void launch_gemv_q4k_unfused(
    const block_q4_K* dW, const half* dx, half* dy, 
    int rows, int cols, cudaStream_t s = 0) {
    
    gemv_q4k_unfused<<<(rows + 255) / 256, 256, 0, s>>>(dW, dx, dy, rows, cols);
}

inline void launch_gemv_q4k_warp(
    const block_q4_K* dW, const half* dx, half* dy, 
    int rows, int cols, cudaStream_t s = 0) {
    
    // 8 warps per block (256 threads total)
    gemv_q4k_warp<32><<<(rows + 7) / 8, 256, 0, s>>>(dW, dx, dy, rows, cols);
}

#endif  // INFERION_CPU_ONLY_KERNELS

}  // namespace inferion::kernels
