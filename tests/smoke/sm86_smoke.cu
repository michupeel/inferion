// Minimal CUDA smoke test for Inferion — SM86 (RTX 3090) validation
// Compile: nvcc -arch=sm_86 -o sm86_smoke tests/smoke/sm86_smoke.cu
// Run:     ./sm86_smoke

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

// Simple BF16 vector addition kernel to verify SM86 compilation and execution
__global__ void bf16_vec_add(const __nv_bfloat16* a, const __nv_bfloat16* b,
                              __nv_bfloat16* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float fa = __bfloat162float(a[idx]);
        float fb = __bfloat162float(b[idx]);
        c[idx] = __float2bfloat16(fa + fb);
    }
}

// Simple FP32 SAXPY kernel (y = a*x + y) as baseline correctness check
__global__ void saxpy_f32(float alpha, const float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = alpha * x[idx] + y[idx];
    }
}

int main() {
    printf("Inferion SM86 Smoke Test\n");
    printf("========================\n\n");

    // Print device info
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("Global Memory: %.0f MiB\n", prop.totalGlobalMem / (1024.0 * 1024.0));
    printf("SMs: %d\n", prop.multiProcessorCount);
#if CUDART_VERSION >= 13000
    printf("Memory Bus Width: %d bits\n\n", prop.memoryBusWidth);
#else
    printf("Clock Rate: %d kHz\n", prop.clockRate);
    printf("Memory Clock: %d kHz\n", prop.memoryClockRate);
    printf("Memory Bus Width: %d bits\n\n", prop.memoryBusWidth);
#endif

    if (prop.major != 8 || prop.minor != 6) {
        printf("WARNING: Expected SM86 (8.6), got %d.%d\n", prop.major, prop.minor);
    }

    const int N = 1 << 20; // 1M elements
    const size_t bytes = N * sizeof(float);

    // Allocate host memory
    float *h_x = (float*)malloc(bytes);
    float *h_y = (float*)malloc(bytes);
    float *h_c = (float*)malloc(bytes);
    if (!h_x || !h_y || !h_c) {
        fprintf(stderr, "Host allocation failed\n");
        return 1;
    }

    // Initialize host data
    for (int i = 0; i < N; i++) {
        h_x[i] = 1.0f;
        h_y[i] = 2.0f;
    }

    // Allocate device memory
    float *d_x, *d_y;
    CHECK_CUDA(cudaMalloc(&d_x, bytes));
    CHECK_CUDA(cudaMalloc(&d_y, bytes));

    // Copy to device
    CHECK_CUDA(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_y, h_y, bytes, cudaMemcpyHostToDevice));

    // Launch SAXPY: y = 3.0 * x + y => expected = 5.0
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    saxpy_f32<<<blocks, threads>>>(3.0f, d_x, d_y, N);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Copy back and verify
    CHECK_CUDA(cudaMemcpy(h_c, d_y, bytes, cudaMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < N; i++) {
        if (h_c[i] != 5.0f) {
            errors++;
            if (errors <= 5) {
                printf("MISMATCH at %d: expected 5.0, got %f\n", i, h_c[i]);
            }
        }
    }

    if (errors == 0) {
        printf("\nSAXPY test PASSED (%d elements verified)\n", N);
    } else {
        printf("\nSAXPY test FAILED (%d errors out of %d)\n", errors, N);
    }

    // BF16 vector add test
    __nv_bfloat16 *h_a = (__nv_bfloat16*)malloc(N * sizeof(__nv_bfloat16));
    __nv_bfloat16 *h_b = (__nv_bfloat16*)malloc(N * sizeof(__nv_bfloat16));
    __nv_bfloat16 *h_result = (__nv_bfloat16*)malloc(N * sizeof(__nv_bfloat16));

    for (int i = 0; i < N; i++) {
        h_a[i] = __float2bfloat16(1.5f);
        h_b[i] = __float2bfloat16(2.5f);
    }

    __nv_bfloat16 *d_a, *d_b, *d_c;
    CHECK_CUDA(cudaMalloc(&d_a, N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_b, N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_c, N * sizeof(__nv_bfloat16)));

    CHECK_CUDA(cudaMemcpy(d_a, h_a, N * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b, N * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    bf16_vec_add<<<blocks, threads>>>(d_a, d_b, d_c, N);
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(h_result, d_c, N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    int bf16_errors = 0;
    for (int i = 0; i < N; i++) {
        float val = __bfloat162float(h_result[i]);
        if (val != 4.0f) {
            bf16_errors++;
            if (bf16_errors <= 5) {
                printf("BF16 MISMATCH at %d: expected 4.0, got %f\n", i, val);
            }
        }
    }

    if (bf16_errors == 0) {
        printf("BF16 vec_add test PASSED (%d elements verified)\n", N);
    } else {
        printf("BF16 vec_add test FAILED (%d errors out of %d)\n", bf16_errors, N);
    }

    // Cleanup
    cudaFree(d_x); cudaFree(d_y);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    free(h_x); free(h_y); free(h_c);
    free(h_a); free(h_b); free(h_result);

    printf("\nSmoke test complete. Exit code: %d\n", (errors == 0 && bf16_errors == 0) ? 0 : 1);
    return (errors == 0 && bf16_errors == 0) ? 0 : 1;
}