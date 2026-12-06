// Inferion Kernel Lab — FP16 GEMV kernel for SM86
// y = W * x where W is [rows x cols] row-major, x is [cols], y is [rows]
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace inferion::kernels {

// Scalar FP16 GEMV: one thread per output element
__global__ void gemv_fp16_scalar(
    const half* __restrict__ W, const half* __restrict__ x,
    half* __restrict__ y, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    const half* w_row = W + (size_t)row * cols;
    for (int c = 0; c < cols; ++c) {
        sum += __half2float(w_row[c]) * __half2float(x[c]);
    }
    y[row] = __float2half(sum);
}

// Vectorized FP16 GEMV using half2 loads (2 elements per load)
__global__ void gemv_fp16_vec2(
    const half* __restrict__ W, const half* __restrict__ x,
    half* __restrict__ y, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    const half* w_row = W + (size_t)row * cols;
    int c = 0;
    // Process pairs with half2
    for (; c + 1 < cols; c += 2) {
        half2 wv = *reinterpret_cast<const half2*>(w_row + c);
        half2 xv = *reinterpret_cast<const half2*>(x + c);
        float2 wf = __half22float2(wv);
        float2 xf = __half22float2(xv);
        sum += wf.x * xf.x + wf.y * xf.y;
    }
    if (c < cols) sum += __half2float(w_row[c]) * __half2float(x[c]);
    y[row] = __float2half(sum);
}

// Warp-reduction FP16 GEMV: multiple threads cooperate per output row
// Each warp computes one or more output elements via reduction
template <int THREADS_PER_ROW>
__global__ void gemv_fp16_warp(
    const half* __restrict__ W, const half* __restrict__ x,
    half* __restrict__ y, int rows, int cols) {

    // blockDim.x = total threads, organized as (cols_per_thread groups) x THREADS_PER_ROW
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    if (warp_id >= rows) return;

    const half* w_row = W + (size_t)warp_id * cols;
    float partial_sum = 0.0f;

    // Each lane processes a strided subset of columns
    for (int c = lane; c < cols; c += 32) {
        partial_sum += __half2float(w_row[c]) * __half2float(x[c]);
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
inline void launch_gemv_fp16_scalar(
    const half* d_W, const half* d_x, half* d_y, int rows, int cols, cudaStream_t stream = 0) {
    int threads = 256;
    int blocks = (rows + threads - 1) / threads;
    gemv_fp16_scalar<<<blocks, threads, 0, stream>>>(d_W, d_x, d_y, rows, cols);
}

inline void launch_gemv_fp16_vec2(
    const half* d_W, const half* d_x, half* d_y, int rows, int cols, cudaStream_t stream = 0) {
    int threads = 256;
    int blocks = (rows + threads - 1) / threads;
    gemv_fp16_vec2<<<blocks, threads, 0, stream>>>(d_W, d_x, d_y, rows, cols);
}

inline void launch_gemv_fp16_warp(
    const half* d_W, const half* d_x, half* d_y, int rows, int cols, cudaStream_t stream = 0) {
    // One warp per row, 32 threads per warp
    int warps_per_block = 8;  // 256 threads per block
    int threads = warps_per_block * 32;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    gemv_fp16_warp<32><<<blocks, threads, 0, stream>>>(d_W, d_x, d_y, rows, cols);
}

}  // namespace inferion::kernels