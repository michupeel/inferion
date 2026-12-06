// Inferion Kernel Lab — Q8_0 quantized GEMV kernel for SM86
// Format: 32 weights per block, each weight is int8, with one FP16 scale per block
// Block layout: [scale:half][weights:int8 x 32] = 2 + 32 = 34 bytes per 32 weights
// Source: GGUF Q8_0 specification (Apache-2.0)
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inferion::kernels {

// Q8_0 block structure: 34 bytes total
struct Q8_0Block {
    half scale;          // 2 bytes
    int8_t weights[32];  // 32 bytes (signed 8-bit integers)
};

static_assert(sizeof(Q8_0Block) == 34, "Q8_0 block must be exactly 34 bytes");

// CPU reference dequantization for Q8_0
inline void dequantize_q8_0_cpu(
    const Q8_0Block* blocks, 
    float* output, 
    int num_blocks) {
    
    for (int b = 0; b < num_blocks; ++b) {
        const Q8_0Block& block = blocks[b];
        float scale = __half2float(block.scale);
        
        for (int i = 0; i < 32; ++i) {
            output[b * 32 + i] = scale * static_cast<float>(block.weights[i]);
        }
    }
}

// CUDA kernel: unfused dequantization followed by GEMV
__global__ void gemv_q8_0_unfused(
    const Q8_0Block* __restrict__ W_blocks,
    const half* __restrict__ x,
    half* __restrict__ y,
    int rows, int cols) {
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    
    float sum = 0.0f;
    const Q8_0Block* w_row = W_blocks + (size_t)row * ((cols + 31) / 32);
    int num_blocks = (cols + 31) / 32;
    
    for (int b = 0; b < num_blocks; ++b) {
        float scale = __half2float(w_row[b].scale);
        const int8_t* weights = w_row[b].weights;
        
        // Process 32 weights in this block
        int base_col = b * 32;
        int limit = min(32, cols - base_col);
        
        for (int i = 0; i < limit; ++i) {
            float w_val = scale * static_cast<float>(weights[i]);
            float x_val = __half2float(x[base_col + i]);
            sum += w_val * x_val;
        }
    }
    
    y[row] = __float2half(sum);
}

// CUDA kernel: fused dequantization and GEMV with warp reduction
template <int THREADS_PER_ROW>
__global__ void gemv_q8_0_warp(
    const Q8_0Block* __restrict__ W_blocks,
    const half* __restrict__ x,
    half* __restrict__ y,
    int rows, int cols) {
    
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    
    if (warp_id >= rows) return;
    
    const Q8_0Block* w_row = W_blocks + (size_t)warp_id * ((cols + 31) / 32);
    int num_blocks = (cols + 31) / 32;
    float partial_sum = 0.0f;
    
    // Each lane processes a strided subset of blocks
    for (int b = lane; b < num_blocks; b += 32) {
        float scale = __half2float(w_row[b].scale);
        const int8_t* weights = w_row[b].weights;
        
        int base_col = b * 32;
        int limit = min(32, cols - base_col);
        
        for (int i = 0; i < limit; ++i) {
            float w_val = scale * static_cast<float>(weights[i]);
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

// Launcher functions
inline void launch_gemv_q8_0_unfused(
    const Q8_0Block* d_W, const half* d_x, half* d_y, 
    int rows, int cols, cudaStream_t stream = 0) {
    
    int threads = 256;
    int blocks = (rows + threads - 1) / threads;
    gemv_q8_0_unfused<<<blocks, threads, 0, stream>>>(d_W, d_x, d_y, rows, cols);
}

inline void launch_gemv_q8_0_warp(
    const Q8_0Block* d_W, const half* d_x, half* d_y, 
    int rows, int cols, cudaStream_t stream = 0) {
    
    int warps_per_block = 8;  // 256 threads per block
    int threads = warps_per_block * 32;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    gemv_q8_0_warp<32><<<blocks, threads, 0, stream>>>(d_W, d_x, d_y, rows, cols);
}

}  // namespace inferion::kernels