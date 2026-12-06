// Inferion Kernel Lab — Q8_0 quantization format correctness tests
#include "inferion/kernels/bench_harness.h"
#include "../src/kernels/sm86/gemv_q8_0.cuh"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <vector>

using namespace inferion::kernels;

// Test Q8_0 dequantization correctness against FP32 reference
bool test_q8_0_dequantization() {
    const int num_blocks = 100;
    const int total_weights = num_blocks * 32;
    
    // Generate random weights and scales
    std::vector<Q8_0Block> blocks(num_blocks);
    std::vector<float> expected_output(total_weights);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> scale_dist(0.01f, 0.1f);
    std::uniform_int_distribution<int> weight_dist(-128, 127);
    
    for (int b = 0; b < num_blocks; ++b) {
        float scale = scale_dist(rng);
        blocks[b].scale = __float2half(scale);
        
        for (int i = 0; i < 32; ++i) {
            int8_t w = static_cast<int8_t>(weight_dist(rng));
            blocks[b].weights[i] = w;
            expected_output[b * 32 + i] = scale * static_cast<float>(w);
        }
    }
    
    // Dequantize using CPU reference
    std::vector<float> actual_output(total_weights);
    dequantize_q8_0_cpu(blocks.data(), actual_output.data(), num_blocks);
    
    // Compare
    double max_error = 0.0;
    for (int i = 0; i < total_weights; ++i) {
        double error = std::abs(actual_output[i] - expected_output[i]);
        max_error = std::max(max_error, error);
    }
    
    printf("Q8_0 dequantization test: max_error=%.6f\n", max_error);
    return max_error < 1e-5;  // Should be exact within FP16 precision
}

// Test GEMV correctness against FP64 CPU reference
bool test_q8_0_gemv_correctness() {
    const int rows = 128;
    const int cols = 1024;
    const int num_blocks_per_row = (cols + 31) / 32;
    
    // Generate random input vector
    std::vector<half> x_host(cols);
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int i = 0; i < cols; ++i) {
        x_host[i] = __float2half(dist(rng));
    }
    
    // Generate random quantized weights
    std::vector<Q8_0Block> W_blocks(rows * num_blocks_per_row);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < num_blocks_per_row; ++b) {
            float scale = dist(rng) * 0.05f;
            W_blocks[r * num_blocks_per_row + b].scale = __float2half(scale);
            
            for (int i = 0; i < 32; ++i) {
                int col = b * 32 + i;
                if (col < cols) {
                    W_blocks[r * num_blocks_per_row + b].weights[i] = 
                        static_cast<int8_t>(dist(rng) * 100);
                } else {
                    W_blocks[r * num_blocks_per_row + b].weights[i] = 0;
                }
            }
        }
    }
    
    // CPU reference: dequantize then compute GEMV in FP64
    std::vector<float> W_dequant(rows * cols);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < num_blocks_per_row; ++b) {
            float scale = __half2float(W_blocks[r * num_blocks_per_row + b].scale);
            for (int i = 0; i < 32; ++i) {
                int col = b * 32 + i;
                if (col < cols) {
                    W_dequant[r * cols + col] = scale * static_cast<float>(
                        W_blocks[r * num_blocks_per_row + b].weights[i]);
                }
            }
        }
    }
    
    std::vector<double> y_reference(rows, 0.0);
    for (int r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int c = 0; c < cols; ++c) {
            sum += static_cast<double>(W_dequant[r * cols + c]) * 
                   static_cast<double>(__half2float(x_host[c]));
        }
        y_reference[r] = sum;
    }
    
    // TODO: Allocate GPU memory and run kernel when GPU is available
    // For now, this is a CPU-only validation test
    
    printf("Q8_0 GEMV correctness test: SKIPPED (requires GPU execution)\n");
    return true;  // Placeholder until GPU tests can run
}

int main() {
    printf("=== Q8_0 Quantization Format Tests ===\n\n");
    
    bool all_passed = true;
    
    all_passed &= test_q8_0_dequantization();
    all_passed &= test_q8_0_gemv_correctness();
    
    printf("\n=== Test Summary ===\n");
    printf("Overall: %s\n", all_passed ? "PASSED" : "FAILED");
    
    return all_passed ? 0 : 1;
}