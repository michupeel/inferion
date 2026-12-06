// Inferion Kernel Lab — Q6_K quantized GEMV kernel for SM86
// Format: 256 weights per superblock with 6-bit precision
// Block layout: [ql: uint8 x 128][qh: uint8 x 64][scales: int8 x 16][d: half] = 210 bytes
// Source: GGML Q6_K specification (MIT license)
// Reference: ggml-org/llama.cpp ggml/src/ggml-quants.c dequantize_row_q6_K
#pragma once

#include "ggml_quant_types.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inferion::kernels {

// CPU reference dequantization for Q6_K
// Implements the exact algorithm from GGML's dequantize_row_q6_K function
inline void dequantize_q6k_cpu(const block_q6_K* blocks, float* output, int num_blocks) {
    for (int b = 0; b < num_blocks; ++b) {
        const block_q6_K& block = blocks[b];
        
        const float d = INFERION_FP16_TO_FP32(block.d);
        const int8_t* sc = block.scales;
        
        const uint8_t* ql = block.ql;
        const uint8_t* qh = block.qh;
        
        // Process in chunks of 128 weights (n = 0, 128)
        for (int n = 0; n < QK_K; n += 128) {
            int is = 0;  // scales index within chunk
            
            // Iterate l = 0..31 to produce 128 weights per chunk
            for (int l = 0; l < 32; ++l) {
                is = l / 16;  // sub-block index within chunk
                
                // First 32 weights: ql[l] low nibble + qh[l] bits 0-1
                int q1 = (ql[l] & 0xF) | ((qh[l] >> 0) & 3) << 4;
                output[b * QK_K + n + l] = d * sc[is + 0] * (q1 - 32);
                
                // Next 32 weights: ql[l+32] low nibble + qh[l] bits 2-3
                int q2 = (ql[l + 32] & 0xF) | ((qh[l] >> 2) & 3) << 4;
                output[b * QK_K + n + l + 32] = d * sc[is + 2] * (q2 - 32);
                
                // Next 32 weights: ql[l] high nibble + qh[l] bits 4-5
                int q3 = (ql[l] >> 4) | ((qh[l] >> 4) & 3) << 4;
                output[b * QK_K + n + l + 64] = d * sc[is + 4] * (q3 - 32);
                
                // Last 32 weights: ql[l+32] high nibble + qh[l] bits 6-7
                int q4 = (ql[l + 32] >> 4) | ((qh[l] >> 6) & 3) << 4;
                output[b * QK_K + n + l + 96] = d * sc[is + 6] * (q4 - 32);
            }
            
            // Advance pointers for next chunk
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

// CUDA kernel: unfused dequantization followed by GEMV
#ifndef INFERION_CPU_ONLY_KERNELS
__global__ void gemv_q6k_unfused(
    const block_q6_K* __restrict__ W,
    const half* __restrict__ x,
    half* __restrict__ y,
    int rows, int cols) {
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    
    float sum = 0.0f;
    const int nb = (cols + QK_K - 1) / QK_K;
    const block_q6_K* wr = W + (size_t)row * nb;
    
    for (int b = 0; b < nb; ++b) {
        const float d = INFERION_FP16_TO_FP32(wr[b].d);
        int bc = b * QK_K;
        
        const int8_t* sc = wr[b].scales;
        const uint8_t* ql = wr[b].ql;
        const uint8_t* qh = wr[b].qh;
        
        // Process in chunks of 128 weights
        for (int n = 0; n < QK_K; n += 128) {
            int is = 0;
            
            for (int l = 0; l < 32; ++l) {
                is = l / 16;
                
                // First 32 weights
                int q1 = (ql[l] & 0xF) | ((qh[l] >> 0) & 3) << 4;
                int c = bc + n + l;
                if (c < cols) {
                    sum += d * sc[is + 0] * (q1 - 32) * __half2float(x[c]);
                }
                
                // Next 32 weights
                int q2 = (ql[l + 32] & 0xF) | ((qh[l] >> 2) & 3) << 4;
                c = bc + n + l + 32;
                if (c < cols) {
                    sum += d * sc[is + 2] * (q2 - 32) * __half2float(x[c]);
                }
                
                // Next 32 weights
                int q3 = (ql[l] >> 4) | ((qh[l] >> 4) & 3) << 4;
                c = bc + n + l + 64;
                if (c < cols) {
                    sum += d * sc[is + 4] * (q3 - 32) * __half2float(x[c]);
                }
                
                // Last 32 weights
                int q4 = (ql[l + 32] >> 4) | ((qh[l] >> 6) & 3) << 4;
                c = bc + n + l + 96;
                if (c < cols) {
                    sum += d * sc[is + 6] * (q4 - 32) * __half2float(x[c]);
                }
            }
            
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    
    y[row] = __float2half(sum);
}

// Warp-reduction variant
template <int TPR>
__global__ void gemv_q6k_warp(
    const block_q6_K* __restrict__ W,
    const half* __restrict__ x,
    half* __restrict__ y,
    int rows, int cols) {
    
    int wid = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    
    if (wid >= rows) return;
    
    const int nb = (cols + QK_K - 1) / QK_K;
    const block_q6_K* wr = W + (size_t)wid * nb;
    
    float ps = 0.0f;
    
    // Each lane processes different blocks
    for (int b = lane; b < nb; b += 32) {
        const float d = INFERION_FP16_TO_FP32(wr[b].d);
        int bc = b * QK_K;
        
        const int8_t* sc = wr[b].scales;
        const uint8_t* ql = wr[b].ql;
        const uint8_t* qh = wr[b].qh;
        
        for (int n = 0; n < QK_K; n += 128) {
            int is = 0;
            
            for (int l = 0; l < 32; ++l) {
                is = l / 16;
                
                int q1 = (ql[l] & 0xF) | ((qh[l] >> 0) & 3) << 4;
                int c = bc + n + l;
                if (c < cols) {
                    ps += d * sc[is + 0] * (q1 - 32) * __half2float(x[c]);
                }
                
                int q2 = (ql[l + 32] & 0xF) | ((qh[l] >> 2) & 3) << 4;
                c = bc + n + l + 32;
                if (c < cols) {
                    ps += d * sc[is + 2] * (q2 - 32) * __half2float(x[c]);
                }
                
                int q3 = (ql[l] >> 4) | ((qh[l] >> 4) & 3) << 4;
                c = bc + n + l + 64;
                if (c < cols) {
                    ps += d * sc[is + 4] * (q3 - 32) * __half2float(x[c]);
                }
                
                int q4 = (ql[l + 32] >> 4) | ((qh[l] >> 6) & 3) << 4;
                c = bc + n + l + 96;
                if (c < cols) {
                    ps += d * sc[is + 6] * (q4 - 32) * __half2float(x[c]);
                }
            }
            
            ql += 64;
            qh += 32;
            sc += 8;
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
inline void launch_gemv_q6k_unfused(
    const block_q6_K* dW, const half* dx, half* dy, 
    int rows, int cols, cudaStream_t s = 0) {
    
    gemv_q6k_unfused<<<(rows + 255) / 256, 256, 0, s>>>(dW, dx, dy, rows, cols);
}

inline void launch_gemv_q6k_warp(
    const block_q6_K* dW, const half* dx, half* dy, 
    int rows, int cols, cudaStream_t s = 0) {
    
    // 8 warps per block (256 threads total)
    gemv_q6k_warp<32><<<(rows + 7) / 8, 256, 0, s>>>(dW, dx, dy, rows, cols);
}

#endif  // INFERION_CPU_ONLY_KERNELS

}  // namespace inferion::kernels
