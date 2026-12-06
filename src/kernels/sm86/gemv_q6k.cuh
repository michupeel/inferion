// Inferion Kernel Lab — Q6_K quantized GEMV kernel for SM86
// Format: 256 weights per superblock with 6-bit precision
// Simplified reference implementation for benchmarking purposes
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inferion::kernels {

// Q6_K uses 6-bit codes with scaling factors
struct Q6KBlock {
    half scales[16];      // 32 bytes - 16 sub-block scales (FP16)
    uint8_t ql[128];      // 128 bytes - lower 4 bits of each weight
    uint8_t qh[64];       // 64 bytes - upper 2 bits packed for all 256 weights
};

static_assert(sizeof(Q6KBlock) == 224, "Q6_K block must be exactly 224 bytes");

// CPU reference dequantization for Q6_K
inline void dequantize_q6k_cpu(
    const Q6KBlock* blocks, 
    float* output, 
    int num_blocks) {
    
    for (int b = 0; b < num_blocks; ++b) {
        const Q6KBlock& block = blocks[b];
        
        for (int i = 0; i < 256; ++i) {
            int subblock = i / 16;
            float scale = __half2float(block.scales[subblock]);
            
            // Extract 6-bit value from ql and qh arrays
            int byte_idx = i / 4;  // Each byte in qh contains 4 2-bit values
            int bit_offset = (i % 4) * 2;
            int upper_bits = (block.qh[byte_idx] >> bit_offset) & 0x03;
            
            int lower_byte = i / 2;
            int lower_nibble = (i % 2) == 0 ? (block.ql[lower_byte] & 0x0F) : 
                                              ((block.ql[lower_byte] >> 4) & 0x0F);
            
            // Combine to get 6-bit value
            int6_t val = (upper_bits << 4) | lower_nibble;
            float w_val = scale * (static_cast<float>(val) - 32.0f) / 32.0f;
            
            output[b * 256 + i] = w_val;
        }
    }
}

// CUDA kernel: unfused dequantization followed by GEMV
__global__ void gemv_q6k_unfused(
    const Q6KBlock* __restrict__ W_blocks,
    const half* __restrict__ x,
    half* __restrict__ y,
    int rows, int cols) {
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    
    float sum = 0.0f;
    const Q6KBlock* w_row = W_blocks + (size_t)row * ((cols + 255) / 256);
    int num_blocks = (cols + 255) / 256;
    
    for (int b = 0; b < num_blocks; ++b) {
        int base_col = b * 256;
        int limit = min(256, cols - base_col);
        
        for (int i = 0; i < limit; ++i) {
            int subblock = i / 16;
            float scale = __half2float(w_row[b].scales[subblock]);
            
            int byte_idx = i / 4;
            int bit_offset = (i % 4) * 2;
            int upper_bits = (w_row[b].qh[byte_idx] >> bit_offset) & 0x03;
            
            int lower_byte = i / 2;
            int lower_nibble = (i % 2) == 0 ? (w_row[b].ql[lower_byte] & 0x0F) : 
                                              ((w_row[b].ql[lower_byte] >> 4) & 0x0F);
            
            int6_t val = (upper_bits << 4) | lower_nibble;
            float w_val = scale * (static_cast<float>(val) - 32.0f) / 32.0f;
            float x_val = __half2float(x[base_col + i]);
            sum += w_val * x_val;
        }
    }
    
    y[row] = __float2half(sum);
}

// Warp-reduction variant
template <int THREADS_PER_ROW>
__global__ void gemv_q6k_warp(
    const Q6KBlock* __restrict__ W_blocks,
    const half* __restrict__ x,
    half* __restrict__ y,
    int rows, int cols) {
    
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    
    if (warp_id >= rows) return;
    
    const Q6KBlock* w_row = W_blocks + (size_t)warp_id * ((cols + 255) / 256);
    int num_blocks = (cols + 255) / 256;
    float partial_sum = 0.0f;
    
    for (int b = lane; b < num_blocks; b += 32) {
        int base_col = b * 256;
        int limit = min(256, cols - base_col);
        
        for (int i = 0; i < limit; ++i) {
            int subblock = i / 16;
            float scale = __half2float(w_row[b].scales[subblock]);
            
            int byte_idx = i / 4;
            int bit_offset = (i % 4) * 2;
            int upper_bits = (w_row[b].qh[byte_idx] >> bit_offset) & 0x03;
            
            int lower_byte = i / 2;
            int lower_nibble = (i % 2) == 0 ? (w_row[b].ql[lower_byte] & 0x0F) : 
                                              ((w_row[b].ql[lower_byte] >> 4) & 0x0F);
            
            int6_t val = (upper_bits << 4) | lower_nibble;
            float w_val = scale * (static_cast<float>(val) - 32.0f) / 32.0f;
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
inline void launch_gemv_q6k_unfused(
    const Q6KBlock* d_W, const half* d_x, half* d_y, 
    int rows, int cols, cudaStream_t stream = 0) {
    
    int threads = 256;
    int blocks = (rows + threads - 1) / threads;
    gemv_q6k_unfused<<<blocks, threads, 0, stream>>>(d_W, d_x, d_y, rows, cols);
}

inline void launch_gemv_q6k_warp(
    const Q6KBlock* d_W, const half* d_x, half* d_y, 
    int rows, int cols, cudaStream_t stream = 0) {
    
    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    gemv_q6k_warp<32><<<blocks, threads, 0, stream>>>(d_W, d_x, d_y, rows, cols);
}

}  // namespace inferion::kernels