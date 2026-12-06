// Inferion Kernel Lab — Q4_K quantized GEMV kernel for SM86
// Format: 256 weights per superblock with hierarchical scaling (K-quants)
// Simplified reference implementation for benchmarking purposes
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inferion::kernels {

// Q4_K uses a more complex layout with sub-block scales
// For benchmarking, we implement a representative structure
struct Q4KBlock {
    half d;               // 2 bytes - global scale
    half dmin;            // 2 bytes - minimum offset  
    uint8_t scales[16];   // 16 bytes - sub-block scales (quantized)
    uint8_t qs[128];      // 128 bytes - 256 4-bit quantized values
};

static_assert(sizeof(Q4KBlock) == 148, "Q4_K block must be exactly 148 bytes");

// CPU reference dequantization for Q4_K
inline void dequantize_q4k_cpu(
    const Q4KBlock* blocks, 
    float* output, 
    int num_blocks) {
    
    for (int b = 0; b < num_blocks; ++b) {
        const Q4KBlock& block = blocks[b];
        float d = __half2float(block.d);
        float dmin = __half2float(block.dmin);
        
        // Dequantize using hierarchical scaling
        for (int i = 0; i < 256; ++i) {
            int subblock = i / 16;  // 16 sub-blocks of 16 weights each
            float sub_scale = static_cast<float>(block.scales[subblock]) / 128.0f;
            
            int byte_idx = i / 2;
            int nibble = (i % 2) == 0 ? (block.qs[byte_idx] & 0x0F) : 
                                        ((block.qs[byte_idx] >> 4) & 0x0F);
            
            // Combine scales and decode 4-bit value
            float combined_scale = d * sub_scale;
            float value = dmin + (static_cast<float>(nibble) - 8.0f) * combined_scale / 15.0f;
            output[b * 256 + i] = value;
        }
    }
}

// CUDA kernel: unfused dequantization followed by GEMV
__global__ void gemv_q4k_unfused(
    const Q4KBlock* __restrict__ W_blocks,
    const half* __restrict__ x,
    half* __restrict__ y,
    int rows, int cols) {
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    
    float sum = 0.0f;
    const Q4KBlock* w_row = W_blocks + (size_t)row * ((cols + 255) / 256);
    int num_blocks = (cols + 255) / 256;
    
    for (int b = 0; b < num_blocks; ++b) {
        float d = __half2float(w_row[b].d);
        float dmin = __half2float(w_row[b].dmin);
        
        int base_col = b * 256;
        int limit = min(256, cols - base_col);
        
        for (int i = 0; i < limit; ++i) {
            int subblock = i / 16;
            float sub_scale = static_cast<float>(w_row[b].scales[subblock]) / 128.0f;
            
            int byte_idx = i / 2;
            int nibble = (i % 2) == 0 ? (w_row[b].qs[byte_idx] & 0x0F) : 
                                        ((w_row[b].qs[byte_idx] >> 4) & 0x0F);
            
            float combined_scale = d * sub_scale;
            float w_val = dmin + (static_cast<float>(nibble) - 8.0f) * combined_scale / 15.0f;
            float x_val = __half2float(x[base_col + i]);
            sum += w_val * x_val;
        }
    }
    
    y[row] = __float2half(sum);
}

// Warp-reduction variant
template <int THREADS_PER_ROW>
__global__ void gemv_q4k_warp(
    const Q4KBlock* __restrict__ W_blocks,
    const half* __restrict__ x,
    half* __restrict__ y,
    int rows, int cols) {
    
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    
    if (warp_id >= rows) return;
    
    const Q4KBlock* w_row = W_blocks + (size_t)warp_id * ((cols + 255) / 256);
    int num_blocks = (cols + 255) / 256;
    float partial_sum = 0.0f;
    
    for (int b = lane; b < num_blocks; b += 32) {
        float d = __half2float(w_row[b].d);
        float dmin = __half2float(w_row[b].dmin);
        
        int base_col = b * 256;
        int limit = min(256, cols - base_col);
        
        for (int i = 0; i < limit; ++i) {
            int subblock = i / 16;
            float sub_scale = static_cast<float>(w_row[b].scales[subblock]) / 128.0f;
            
            int byte_idx = i / 2;
            int nibble = (i % 2) == 0 ? (w_row[b].qs[byte_idx] & 0x0F) : 
                                        ((w_row[b].qs[byte_idx] >> 4) & 0x0F);
            
            float combined_scale = d * sub_scale;
            float w_val = dmin + (static_cast<float>(nibble) - 8.0f) * combined_scale / 15.0f;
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
inline void launch_gemv_q4k_unfused(
    const Q4KBlock* d_W, const half* d_x, half* d_y, 
    int rows, int cols, cudaStream_t stream = 0) {
    
    int threads = 256;
    int blocks = (rows + threads - 1) / threads;
    gemv_q4k_unfused<<<blocks, threads, 0, stream>>>(d_W, d_x, d_y, rows, cols);
}

inline void launch_gemv_q4k_warp(
    const Q4KBlock* d_W, const half* d_x, half* d_y, 
    int rows, int cols, cudaStream_t stream = 0) {
    
    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    gemv_q4k_warp<32><<<blocks, threads, 0, stream>>>(d_W, d_x, d_y, rows, cols);
}

}  // namespace inferion::kernels