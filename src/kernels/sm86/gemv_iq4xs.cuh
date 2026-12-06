// Inferion Kernel Lab — IQ4_XS quantized GEMV kernel for SM86
// Format: 256 weights per superblock, using 4-bit codes with scale/min values
// This is a simplified reference implementation matching GGUF IQ4_XS layout
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inferion::kernels {

// IQ4_XS uses complex packing; for benchmarking we use a simplified block structure
// that captures the essential 4-bit quantization behavior
struct IQ4XSBlock {
    half scale;           // 2 bytes - global scale for superblock
    half min_val;         // 2 bytes - minimum value offset
    uint8_t codes[128];   // 128 bytes - 256 4-bit codes packed (2 per byte)
};

static_assert(sizeof(IQ4XSBlock) == 132, "IQ4_XS block must be exactly 132 bytes");

// CPU reference dequantization for IQ4_XS
inline void dequantize_iq4xs_cpu(
    const IQ4XSBlock* blocks, 
    float* output, 
    int num_blocks) {
    
    for (int b = 0; b < num_blocks; ++b) {
        const IQ4XSBlock& block = blocks[b];
        float scale = __half2float(block.scale);
        float min_val = __half2float(block.min_val);
        
        // Unpack 256 4-bit codes from 128 bytes
        for (int i = 0; i < 256; ++i) {
            int byte_idx = i / 2;
            int nibble = (i % 2) == 0 ? (block.codes[byte_idx] & 0x0F) : 
                                        ((block.codes[byte_idx] >> 4) & 0x0F);
            
            // Map 4-bit code to value range [min_val, min_val + scale * 15]
            float normalized = static_cast<float>(nibble) / 15.0f;
            output[b * 256 + i] = min_val + normalized * (scale - min_val);
        }
    }
}

// CUDA kernel: unfused dequantization followed by GEMV
__global__ void gemv_iq4xs_unfused(
    const IQ4XSBlock* __restrict__ W_blocks,
    const half* __restrict__ x,
    half* __restrict__ y,
    int rows, int cols) {
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    
    float sum = 0.0f;
    const IQ4XSBlock* w_row = W_blocks + (size_t)row * ((cols + 255) / 256);
    int num_blocks = (cols + 255) / 256;
    
    for (int b = 0; b < num_blocks; ++b) {
        float scale = __half2float(w_row[b].scale);
        float min_val = __half2float(w_row[b].min_val);
        
        int base_col = b * 256;
        int limit = min(256, cols - base_col);
        
        for (int i = 0; i < limit; ++i) {
            int byte_idx = i / 2;
            int nibble = (i % 2) == 0 ? (w_row[b].codes[byte_idx] & 0x0F) : 
                                        ((w_row[b].codes[byte_idx] >> 4) & 0x0F);
            
            float normalized = static_cast<float>(nibble) / 15.0f;
            float w_val = min_val + normalized * (scale - min_val);
            float x_val = __half2float(x[base_col + i]);
            sum += w_val * x_val;
        }
    }
    
    y[row] = __float2half(sum);
}

// Warp-reduction variant
template <int THREADS_PER_ROW>
__global__ void gemv_iq4xs_warp(
    const IQ4XSBlock* __restrict__ W_blocks,
    const half* __restrict__ x,
    half* __restrict__ y,
    int rows, int cols) {
    
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    
    if (warp_id >= rows) return;
    
    const IQ4XSBlock* w_row = W_blocks + (size_t)warp_id * ((cols + 255) / 256);
    int num_blocks = (cols + 255) / 256;
    float partial_sum = 0.0f;
    
    for (int b = lane; b < num_blocks; b += 32) {
        float scale = __half2float(w_row[b].scale);
        float min_val = __half2float(w_row[b].min_val);
        
        int base_col = b * 256;
        int limit = min(256, cols - base_col);
        
        for (int i = 0; i < limit; ++i) {
            int byte_idx = i / 2;
            int nibble = (i % 2) == 0 ? (w_row[b].codes[byte_idx] & 0x0F) : 
                                        ((w_row[b].codes[byte_idx] >> 4) & 0x0F);
            
            float normalized = static_cast<float>(nibble) / 15.0f;
            float w_val = min_val + normalized * (scale - min_val);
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
inline void launch_gemv_iq4xs_unfused(
    const IQ4XSBlock* d_W, const half* d_x, half* d_y, 
    int rows, int cols, cudaStream_t stream = 0) {
    
    int threads = 256;
    int blocks = (rows + threads - 1) / threads;
    gemv_iq4xs_unfused<<<blocks, threads, 0, stream>>>(d_W, d_x, d_y, rows, cols);
}

inline void launch_gemv_iq4xs_warp(
    const IQ4XSBlock* d_W, const half* d_x, half* d_y, 
    int rows, int cols, cudaStream_t stream = 0) {
    
    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    gemv_iq4xs_warp<32><<<blocks, threads, 0, stream>>>(d_W, d_x, d_y, rows, cols);
}

}  // namespace inferion::kernels