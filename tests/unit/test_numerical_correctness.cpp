// Inferion Kernel Lab — Unit tests for numerical correctness framework
// Tests the correctness gate with known valid and invalid output arrays
#include "inferion/kernels/numerical_correctness.h"
#include <iostream>
// Keep assertions active when the build script selects Release.
#undef NDEBUG
#include <cassert>
#include <random>

using namespace inferion::kernels;

void test_compute_error_metrics_perfect_match() {
    std::cout << "Test: Perfect match (zero error)" << std::endl;
    
    std::vector<double> ref = {1.0, 2.0, 3.0, 4.0, 5.0};
    std::vector<float> test = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    
    auto metrics = compute_error_metrics(ref, test);
    
    assert(metrics.max_abs_error == 0.0);
    assert(metrics.mean_abs_error == 0.0);
    assert(metrics.relative_l2_error == 0.0);
    assert(std::abs(metrics.cosine_similarity - 1.0) < 1e-6);
    assert(metrics.nan_count == 0);
    assert(metrics.inf_count == 0);
    assert(!metrics.has_nan_or_inf);
    
    std::cout << "  PASSED" << std::endl;
}

void test_compute_error_metrics_small_error() {
    std::cout << "Test: Small numerical error (within tolerance)" << std::endl;
    
    std::vector<double> ref = {1.0, 2.0, 3.0, 4.0, 5.0};
    std::vector<float> test = {1.001f, 2.001f, 2.999f, 4.001f, 4.999f};
    
    auto metrics = compute_error_metrics(ref, test);
    
    // Errors should be small but non-zero
    assert(metrics.max_abs_error > 0.0);
    assert(metrics.max_abs_error < 0.01);
    assert(metrics.relative_l2_error > 0.0);
    assert(metrics.relative_l2_error < 0.01);
    assert(metrics.cosine_similarity > 0.99);
    assert(!metrics.has_nan_or_inf);
    
    std::cout << "  PASSED" << std::endl;
}

void test_compute_error_metrics_with_nan() {
    std::cout << "Test: Output contains NaN" << std::endl;
    
    std::vector<double> ref = {1.0, 2.0, 3.0};
    std::vector<float> test = {1.0f, std::nanf(""), 3.0f};
    
    auto metrics = compute_error_metrics(ref, test);
    
    assert(metrics.nan_count == 1);
    assert(metrics.has_nan_or_inf);
    
    std::cout << "  PASSED" << std::endl;
}

void test_compute_error_metrics_with_inf() {
    std::cout << "Test: Output contains Inf" << std::endl;
    
    std::vector<double> ref = {1.0, 2.0, 3.0};
    std::vector<float> test = {1.0f, std::numeric_limits<float>::infinity(), 3.0f};
    
    auto metrics = compute_error_metrics(ref, test);
    
    assert(metrics.inf_count == 1);
    assert(metrics.has_nan_or_inf);
    
    std::cout << "  PASSED" << std::endl;
}

void test_compute_error_metrics_zero_vectors() {
    std::cout << "Test: Both vectors are zero" << std::endl;
    
    std::vector<double> ref = {0.0, 0.0, 0.0};
    std::vector<float> test = {0.0f, 0.0f, 0.0f};
    
    auto metrics = compute_error_metrics(ref, test);
    
    assert(metrics.max_abs_error == 0.0);
    assert(metrics.relative_l2_error == 0.0);
    // Cosine similarity should be 1.0 for identical zero vectors
    assert(std::abs(metrics.cosine_similarity - 1.0) < 1e-6);
    
    std::cout << "  PASSED" << std::endl;
}

void test_compute_error_metrics_mismatched_sizes() {
    std::cout << "Test: Mismatched vector sizes" << std::endl;
    
    std::vector<double> ref = {1.0, 2.0, 3.0};
    std::vector<float> test = {1.0f, 2.0f};  // One element short
    
    auto metrics = compute_error_metrics(ref, test);
    
    assert(metrics.has_nan_or_inf);  // Should flag as invalid
    
    std::cout << "  PASSED" << std::endl;
}

void test_passes_gate_valid_q8_0() {
    std::cout << "Test: Valid Q8_0 output passes gate" << std::endl;
    
    ErrorMetrics m;
    m.max_abs_error = 0.05;
    m.mean_abs_error = 0.005;
    m.relative_l2_error = 0.02;
    m.cosine_similarity = 0.995;
    m.has_nan_or_inf = false;
    
    auto tolerance = get_tolerance("Q8_0");
    bool passed = passes_gate(m, tolerance);
    
    assert(passed);
    
    std::cout << "  PASSED" << std::endl;
}

void test_passes_gate_invalid_max_abs() {
    std::cout << "Test: Invalid max_abs_error fails gate" << std::endl;
    
    ErrorMetrics m;
    m.max_abs_error = 0.5;  // Exceeds Q8_0 threshold of 0.1
    m.mean_abs_error = 0.005;
    m.relative_l2_error = 0.02;
    m.cosine_similarity = 0.995;
    m.has_nan_or_inf = false;
    
    auto tolerance = get_tolerance("Q8_0");
    bool passed = passes_gate(m, tolerance);
    
    assert(!passed);
    
    std::cout << "  PASSED" << std::endl;
}

void test_passes_gate_invalid_rel_l2() {
    std::cout << "Test: Invalid relative_l2_error fails gate" << std::endl;
    
    ErrorMetrics m;
    m.max_abs_error = 0.05;
    m.mean_abs_error = 0.005;
    m.relative_l2_error = 0.1;  // Exceeds Q8_0 threshold of 0.05
    m.cosine_similarity = 0.995;
    m.has_nan_or_inf = false;
    
    auto tolerance = get_tolerance("Q8_0");
    bool passed = passes_gate(m, tolerance);
    
    assert(!passed);
    
    std::cout << "  PASSED" << std::endl;
}

void test_passes_gate_invalid_cosine() {
    std::cout << "Test: Invalid cosine_similarity fails gate" << std::endl;
    
    ErrorMetrics m;
    m.max_abs_error = 0.05;
    m.mean_abs_error = 0.005;
    m.relative_l2_error = 0.02;
    m.cosine_similarity = 0.95;  // Below Q8_0 threshold of 0.99
    m.has_nan_or_inf = false;
    
    auto tolerance = get_tolerance("Q8_0");
    bool passed = passes_gate(m, tolerance);
    
    assert(!passed);
    
    std::cout << "  PASSED" << std::endl;
}

void test_passes_gate_with_nan() {
    std::cout << "Test: NaN in output fails gate" << std::endl;
    
    ErrorMetrics m;
    m.max_abs_error = 0.05;
    m.mean_abs_error = 0.005;
    m.relative_l2_error = 0.02;
    m.cosine_similarity = 0.995;
    m.has_nan_or_inf = true;
    m.nan_count = 1;
    
    auto tolerance = get_tolerance("Q8_0");
    bool passed = passes_gate(m, tolerance);
    
    assert(!passed);
    
    std::cout << "  PASSED" << std::endl;
}

void test_diagnose_gate_failure() {
    std::cout << "Test: Diagnostic failure explanation" << std::endl;
    
    ErrorMetrics m;
    m.max_abs_error = 0.5;  // Too high
    m.mean_abs_error = 0.005;
    m.relative_l2_error = 0.1;  // Too high
    m.cosine_similarity = 0.995;
    m.has_nan_or_inf = false;
    
    auto tolerance = get_tolerance("Q8_0");
    std::string diagnosis = diagnose_gate_failure(m, tolerance);
    
    // Should mention both failed conditions
    assert(diagnosis.find("max_abs_error") != std::string::npos);
    assert(diagnosis.find("relative_l2_error") != std::string::npos);
    
    std::cout << "  Diagnosis: " << diagnosis << std::endl;
    std::cout << "  PASSED" << std::endl;
}

void test_tolerance_values() {
    std::cout << "Test: Tolerance values are reasonable" << std::endl;
    
    auto q8_tol = get_tolerance("Q8_0");
    assert(q8_tol.max_abs == 0.1);
    assert(q8_tol.mean_abs == 0.01);
    assert(q8_tol.rel_l2 == 0.05);
    assert(q8_tol.min_cos == 0.99);
    
    auto q4k_tol = get_tolerance("Q4_K");
    assert(q4k_tol.max_abs == 0.5);
    assert(q4k_tol.mean_abs == 0.05);
    assert(q4k_tol.rel_l2 == 0.15);
    assert(q4k_tol.min_cos == 0.95);
    
    auto q6k_tol = get_tolerance("Q6_K");
    assert(q6k_tol.max_abs == 0.2);
    assert(q6k_tol.mean_abs == 0.02);
    assert(q6k_tol.rel_l2 == 0.08);
    assert(q6k_tol.min_cos == 0.98);
    
    std::cout << "  PASSED" << std::endl;
}

int main() {
    std::cout << "=== Numerical Correctness Framework Unit Tests ===" << std::endl;
    
    try {
        test_compute_error_metrics_perfect_match();
        test_compute_error_metrics_small_error();
        test_compute_error_metrics_with_nan();
        test_compute_error_metrics_with_inf();
        test_compute_error_metrics_zero_vectors();
        test_compute_error_metrics_mismatched_sizes();
        
        test_passes_gate_valid_q8_0();
        test_passes_gate_invalid_max_abs();
        test_passes_gate_invalid_rel_l2();
        test_passes_gate_invalid_cosine();
        test_passes_gate_with_nan();
        
        test_diagnose_gate_failure();
        test_tolerance_values();
        
        std::cout << "\n=== ALL TESTS PASSED ===" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Test failed with exception: " << e.what() << std::endl;
        return 1;
    }
}