// Inferion Kernel Lab — Software NVFP4 quantized GEMV kernel for SM86
// Format: 4-bit floating point codes with per-block scaling
// Simplified reference implementation matching qwengine NVFP4 approach
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inferion::kernels {

// NVFP4 uses 4-bit float representation (E2M1 format)
// Block structure: scale + packed 4-bit codes
struct NVFP4Block {
    half scale;           // 2 bytes - block scale factor
    uint8_t codes[64];    // 64 bytes - 128 4-bit FP4 codes (2 per byte)
};

static_assert(sizeof(NVFP4Block) == 66, "NVFP4 block must be exactly 66 bytes");

// E2M1 format: 1 sign bit, 2 exponent bits, 1 mantissa bit
// Values: {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}
inline float decode_e2m1(uint8_t code) {
    static const float e2m1_values[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return e2m1_values[code & 0x0F];
}

// CPU reference dequantization for NVFP4
inline void dequantize_nvfp4_cpu(
    const NVFP4Block* blocks, 
    float* output, 
    int num_blocks) {
    
    for (int b = 0; b < num_blocks; ++b) {
        const NVFP4Block& block = blocks[b];
        float scale = __half2float(block.scale);
        
        for (int i = 0; i < 128; ++i) {
            int byte_idx = i / 2;
            uint8_t code = (i % 2) == 0 ? (block.codes[byte_idx] & 0x0F) : 
                                          ((block.codes[byte_idx] >> 4) & 0x0F);
            
            float fp4_val = decode_e2m1(code);
            output[b * 128 + i] = scale * fp4_val;
        }
    }
}

// CUDA kernel: unfused dequantization followed by GEMV
__global__ void gemv_nvfp4_unfused(
    const NVFP4Block* __restrict__ W_blocks,
    const half* __restrict__ x,
    half* __restrict__ y,
    int rows, int cols) {
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    
    float sum = 0.0f;
    const NVFP4Block* w_row = W_blocks + (size_t)row * ((cols + 127) / 128);
    int num_blocks = (cols + 127) / 128;
    
    for (int b = 0; b < num_blocks; ++b) {
        float scale = __half2float(w_row[b].scale);
        
        int base_col = b * 128;
        int limit = min(128, cols - base_col);
        
        for (int i = 0; i < limit; ++i) {
            int byte_idx = i / 2;
            uint8_t code = (i % 2) == 0 ? (w_row[b].codes[byte_idx] & 0x0F) : 
                                          ((w_row[b].codes[byte_idx] >> 4) & 0x0F);
            
            float fp4_val = decode_e2m1(code);
            float w_val = scale * fp4_val;
            float x_val = __half2float(x[base_col + i]);
            sum += w_val * x_val;
        }
    }
    
    y[row] = __float2half(sum);
}

// Warp-reduction variant
template <int THREADS_PER_ROW>
__global__ void gemv_nvfp4_warp(
    const NVFP4Block* __restrict__ W_blocks,
    const half* __restrict__ x,
    half* __restrict__ y,
    int rows, int cols) {
    
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    
    if (warp_id >= rows) return;
    
    const NVFP4Block* w_row = W_blocks + (size_t)warp_id * ((cols + 127) / 128);
    int num_blocks = (cols + 127) / 128;
    float partial_sum = 0.0f;
    
    for (int b = lane; b < num_blocks; b += 32) {
        float scale = __half2float(w_row[b].scale);
        
        int base_col = b * 128;
        int limit = min(128, cols - base_col);
        
        for (int i = 0; i < limit; ++i) {
            int byte_idx = i / 2;
            uint8_t code = (i % 2) == 0 ? (w_row[b].codes[byte_idx] & 0x0F) : 
                                          ((w_row[b].codes[byte_idx] >> 4) & 0x0F);
            
            float fp4_val = decode_e2m1(code);
            float w_val = scale * fp4_val;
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
inline void launch_gemv_nvfp4_unfused(
    const NVFP4Block* d_W, const half* d_x, half* d_y, 
    int rows, int cols, cudaStream_t stream = 0) {
    
    int threads = 256;
    int blocks = (rows + threads - 1) / threads;
    gemv_nvfp4_unfused<<<blocks, threads, 0, stream>>>(d_W, d_x, d_y, rows, cols);
}

inline void launch_gemv_nvfp4_warp(
    const NVFP4Block* d_W, const half* d_x, half* d_y, 
    int rows, int cols, cudaStream_t stream = 0) {
    
    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    gemv_nvfp4_warp<32><<<blocks, threads, 0, stream>>>(d_W, d_x, d_y, rows, cols);
}

}  // namespace inferion::kernels