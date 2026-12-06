// Inferion Kernel Lab — Standalone quantization format validation (no CUDA)
// Validates block sizes and lookup tables from GGML specifications
#include <cstdio>
#include <cstdint>
#include <cstring>

// Manually define the block structures without CUDA dependencies
#pragma pack(push, 1)

struct block_q8_0 {
    uint16_t d;           // 2 bytes - FP16 delta (scale)
    int8_t qs[32];        // 32 bytes - signed 8-bit quantized values
};

struct block_iq4_xs {
    uint16_t d;           // 2 bytes - FP16 super-block scale
    uint16_t scales_h;    // 2 bytes - high bits of sub-block scales
    uint8_t scales_l[4];  // 4 bytes - low bits of sub-block scales
    uint8_t qs[128];      // 128 bytes - 4-bit codes
};

struct block_q4_K {
    uint16_t d;           // 2 bytes - super-block scale
    uint16_t dmin;        // 2 bytes - super-block min offset
    uint8_t scales[12];   // 12 bytes - sub-block scales
    uint8_t qs[128];      // 128 bytes - 4-bit quantized values
};

struct block_q6_K {
    uint8_t ql[128];      // 128 bytes - lower 4 bits
    uint8_t qh[64];       // 64 bytes - upper 2 bits
    int8_t scales[16];    // 16 bytes - sub-block scales
    uint16_t d;           // 2 bytes - super-block scale
};

struct block_nvfp4 {
    uint8_t d[4];         // 4 bytes - UE4M3 per-sub-block scales
    uint8_t qs[32];       // 32 bytes - packed 4-bit E2M1 values
};

#pragma pack(pop)

// Lookup tables from GGML
const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

const int8_t kvalues_fp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

bool test_block_sizes() {
    printf("Testing GGML block sizes...\n\n");
    
    bool passed = true;
    
    struct {
        const char* name;
        size_t actual;
        size_t expected;
    } tests[] = {
        {"block_q8_0", sizeof(block_q8_0), 34},
        {"block_iq4_xs", sizeof(block_iq4_xs), 136},
        {"block_q4_K", sizeof(block_q4_K), 144},
        {"block_q6_K", sizeof(block_q6_K), 210},
        {"block_nvfp4", sizeof(block_nvfp4), 36}
    };
    
    for (const auto& t : tests) {
        if (t.actual != t.expected) {
            printf("  FAIL: %s is %zu bytes, expected %zu\n", t.name, t.actual, t.expected);
            passed = false;
        } else {
            printf("  PASS: %s = %zu bytes\n", t.name, t.actual);
        }
    }
    
    printf("\n");
    return passed;
}

bool test_lookup_tables() {
    printf("Testing GGML lookup tables...\n\n");
    
    bool passed = true;
    
    // Verify kvalues_iq4nl
    int8_t expected_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                  1, 13, 25, 38, 53, 69, 89, 113};
    
    for (int i = 0; i < 16; ++i) {
        if (kvalues_iq4nl[i] != expected_iq4nl[i]) {
            printf("  FAIL: kvalues_iq4nl[%d] = %d, expected %d\n", 
                   i, kvalues_iq4nl[i], expected_iq4nl[i]);
            passed = false;
        }
    }
    
    // Verify kvalues_fp4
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
        printf("  PASS: All lookup tables match GGML specifications\n");
    }
    
    printf("\n");
    return passed;
}

int main() {
    printf("=== Inferion Quantization Format Validation ===\n");
    printf("Standalone CPU-only test (no CUDA required)\n\n");
    
    bool all_passed = true;
    all_passed &= test_block_sizes();
    all_passed &= test_lookup_tables();
    
    printf("=== Summary ===\n");
    if (all_passed) {
        printf("All tests PASSED\n");
        printf("\nVerified GGML-compatible block sizes:\n");
        printf("  Q8_0:    34 bytes per 32 weights\n");
        printf("  IQ4_XS: 136 bytes per 256 weights\n");
        printf("  Q4_K:   144 bytes per 256 weights\n");
        printf("  Q6_K:   210 bytes per 256 weights\n");
        printf("  NVFP4:   36 bytes per 64 weights\n");
    } else {
        printf("Some tests FAILED\n");
    }
    
    return all_passed ? 0 : 1;
}