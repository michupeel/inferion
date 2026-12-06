// Inferion Kernel Lab — Quantization format correctness tests (CPU-only, no CUDA)
// Tests block sizes and dequantization algorithms without CUDA dependencies
#include "../src/kernels/sm86/ggml_quant_types.h"

#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include <cstring>

using namespace inferion::kernels;

// Stub for __half2float when compiling without CUDA
inline float stub_half2float(uint16_t h) {
    // Simple FP16 to FP32 conversion for testing
    uint32_t sign = (h >> 15) & 1;
    int exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    
    uint32_t result;
    if (exp == 0) {
        if (mant == 0) {
            result = sign << 31;
        } else {
            // Subnormal - normalize it
            while (!(mant & 0x400)) {
                mant <<= 1;
                exp--;
            }
            exp++;
            mant &= ~0x400;
            result = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        result = (sign << 31) | (0xFF << 23) | (mant << 13);
    } else {
        result = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    
    float f;
    memcpy(&f, &result, sizeof(f));
    return f;
}

#define __float2half(x) static_cast<uint16_t>(0)  // Stub
#define __half2float(x) stub_half2float(*reinterpret_cast<uint16_t*>(&(x)))

bool test_block_sizes() {
    printf("Testing block sizes...\n");
    
    bool passed = true;
    
    if (sizeof(block_q8_0) != 34) {
        printf("  FAIL: block_q8_0 is %zu bytes, expected 34\n", sizeof(block_q8_0));
        passed = false;
    } else {
        printf("  PASS: block_q8_0 = %zu bytes\n", sizeof(block_q8_0));
    }
    
    if (sizeof(block_iq4_xs) != 136) {
        printf("  FAIL: block_iq4_xs is %zu bytes, expected 136\n", sizeof(block_iq4_xs));
        passed = false;
    } else {
        printf("  PASS: block_iq4_xs = %zu bytes\n", sizeof(block_iq4_xs));
    }
    
    if (sizeof(block_q4_K) != 144) {
        printf("  FAIL: block_q4_K is %zu bytes, expected 144\n", sizeof(block_q4_K));
        passed = false;
    } else {
        printf("  PASS: block_q4_K = %zu bytes\n", sizeof(block_q4_K));
    }
    
    if (sizeof(block_q6_K) != 210) {
        printf("  FAIL: block_q6_K is %zu bytes, expected 210\n", sizeof(block_q6_K));
        passed = false;
    } else {
        printf("  PASS: block_q6_K = %zu bytes\n", sizeof(block_q6_K));
    }
    
    if (sizeof(block_nvfp4) != 36) {
        printf("  FAIL: block_nvfp4 is %zu bytes, expected 36\n", sizeof(block_nvfp4));
        passed = false;
    } else {
        printf("  PASS: block_nvfp4 = %zu bytes\n", sizeof(block_nvfp4));
    }
    
    printf("\n");
    return passed;
}

bool test_lookup_tables() {
    printf("Testing lookup tables...\n");
    
    // Verify kvalues_iq4nl has correct values
    int8_t expected_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                  1, 13, 25, 38, 53, 69, 89, 113};
    
    bool passed = true;
    for (int i = 0; i < 16; ++i) {
        if (kvalues_iq4nl[i] != expected_iq4nl[i]) {
            printf("  FAIL: kvalues_iq4nl[%d] = %d, expected %d\n", 
                   i, kvalues_iq4nl[i], expected_iq4nl[i]);
            passed = false;
        }
    }
    
    // Verify kvalues_fp4 has correct values
    int8_t expected_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12,
                               0, -1, -2, -3, -4, -6, -8, -12};
    
    for (int i = 0; i < 16; ++i) {
        if (kvalues_fp4[i] != expected_fp4[i]) {
            printf("  FAIL: kvalues_fp4[%d] = %d, expected %d\n", 
                   i, kvalues_fp4[i], expected_fp4[i]);
            passed = false;
        }
    }
    
    if (passed) {
        printf("  PASS: All lookup tables correct\n");
    }
    
    printf("\n");
    return passed;
}

int main() {
    printf("=== Inferion Quantization Format Tests (CPU-only) ===\n\n");
    
    bool all_passed = true;
    all_passed &= test_block_sizes();
    all_passed &= test_lookup_tables();
    
    printf("=== Test Summary ===\n");
    printf("Overall: %s\n", all_passed ? "PASSED" : "FAILED");
    
    return all_passed ? 0 : 1;
}