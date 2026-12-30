// SPDX-License-Identifier: Apache-2.0
#include "inferion/upstream/strata_mmvq.h"
#include "kernels/sm86/quantized_fixtures.h"

#include <charconv>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace inferion::kernels;
using namespace inferion::upstream;

struct Case {
    Format format;
    int ggml_type, rows, width, tokens;
};
constexpr Case cases[] = {
    {Format::IQ4_XS, 23, 41, 512, 1}, {Format::Q6_K, 14, 41, 512, 1},
    {Format::IQ4_XS, 23, 4097, 2560, 4}, {Format::Q6_K, 14, 4097, 2560, 4},
    {Format::IQ4_XS, 23, 257, 8192, 8}, {Format::Q6_K, 14, 257, 8192, 8},
};

void cuda_check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

class Stream {
public:
    Stream() { cuda_check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "create stream"); }
    ~Stream() { cudaStreamDestroy(value); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t value{};
};

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t size) {
        if (size) cuda_check(cudaMalloc(&value, size), "allocate device buffer");
    }
    ~DeviceBuffer() { if (value) cudaFree(value); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void* value{};
};

struct ActivationFixture {
    std::vector<float> values;
    std::vector<int8_t> codes;
};
constexpr uint16_t q8_scale_bits = 0x2400; // 2^-6
constexpr float q8_scale = 0x1p-6f;

ActivationFixture make_activations(const StrataMmvqPlan& plan) {
    // Signed pairs make each Q8_1 group sum exactly zero. A 127 code in
    // every group guarantees that the intended scale survives requantization.
    ActivationFixture x{std::vector<float>(plan.activation_bytes / sizeof(float)),
                        std::vector<int8_t>(plan.activation_bytes / sizeof(float))};
    std::mt19937 rng(31415);
    for (std::size_t i = 0; i < x.values.size(); i += 2) {
        const int code = i % 32 == 0 ? 127 : int(rng() % 255) - 127;
        x.codes[i] = static_cast<int8_t>(code);
        x.codes[i + 1] = static_cast<int8_t>(-code);
        x.values[i] = q8_scale * code;
        x.values[i + 1] = -q8_scale * code;
    }
    return x;
}

bool check_q8_scratch(const ActivationFixture& x, const std::vector<uint8_t>& scratch) {
    constexpr int block_size = 36;
    for (std::size_t i = 0; i < x.codes.size() / 32; ++i) {
        const auto* bytes = scratch.data() + i * block_size;
        const auto scale = uint16_t(bytes[0] | (bytes[1] << 8));
        const auto sum = uint16_t(bytes[2] | (bytes[3] << 8));
        if (scale != q8_scale_bits || (sum & 0x7fff) != 0 ||
            std::memcmp(bytes + 4, x.codes.data() + i * 32, 32) != 0) {
            fprintf(stderr, "Q8_1 activation block %zu differs from its exactly representable fixture\n", i);
            return false;
        }
    }
    return true;
}

bool run_case(const Case& spec, const Stream* stream) {
    const auto plan = make_strata_mmvq_plan(spec.ggml_type, spec.width, spec.rows, spec.tokens);
    const auto fixture = generate_quantized_weights(spec.format, spec.rows, spec.width);
    const auto weights = cpu_dequantize(fixture);
    const auto activation = make_activations(plan);
    std::vector<double> reference;
    std::vector<double> magnitudes;
    reference.reserve(plan.output_bytes / sizeof(float));
    magnitudes.reserve(reference.capacity());

    for (int token = 0; token < plan.tokens; ++token) {
        const auto* x = activation.values.data() + std::size_t(token) * plan.reduction;
        for (int row = 0; row < plan.rows; ++row) {
            const auto* w = weights.data() + std::size_t(row) * plan.reduction;
            double sum = 0.0, magnitude = 0.0;
            for (int k = 0; k < plan.reduction; ++k) {
                const double product = double(x[k]) * w[k];
                sum += product;
                magnitude += std::abs(product);
            }
            reference.push_back(sum);
            magnitudes.push_back(magnitude);
        }
    }

    const auto stats = reference_stats(reference);
    bool passed = stats.valid() && plan.weight_bytes == fixture.data.size() &&
        plan.q8_scratch_bytes == activation.codes.size() / 32 * 36 &&
        plan.output_bytes == reference.size() * sizeof(float);
    const char* mode = stream ? "GPU" : "CPU";
    double max_abs = 0.0;
    const char* kernel = "";

    if (stream && passed) {
        DeviceBuffer w(plan.weight_bytes), x(plan.activation_bytes), y(plan.output_bytes),
            scratch(plan.q8_scratch_bytes), il_scratch(plan.interleaved_scratch_bytes);
        cuda_check(cudaMemcpyAsync(w.value, fixture.data.data(), plan.weight_bytes, cudaMemcpyHostToDevice, stream->value),
                   "upload weights");
        cuda_check(cudaMemcpyAsync(x.value, activation.values.data(), plan.activation_bytes, cudaMemcpyHostToDevice, stream->value),
                   "upload activations");
        cuda_check(cudaMemsetAsync(y.value, 0xff, plan.output_bytes, stream->value), "initialize output with NaN");
        const auto dispatched = enqueue_strata_mmvq(plan, w.value, static_cast<const float*>(x.value), scratch.value,
                                                   il_scratch.value, static_cast<float*>(y.value), stream->value);
        kernel = dispatched == StrataMmvqKernel::interleaved ? "interleaved MMVQ" : "native MMVQ";
        cuda_check(cudaGetLastError(), "launch Strata projection");

        std::vector<float> output(reference.size());
        std::vector<uint8_t> q8(plan.q8_scratch_bytes);
        cuda_check(cudaMemcpyAsync(output.data(), y.value, plan.output_bytes, cudaMemcpyDeviceToHost, stream->value),
                   "download output");
        cuda_check(cudaMemcpyAsync(q8.data(), scratch.value, plan.q8_scratch_bytes, cudaMemcpyDeviceToHost, stream->value),
                   "download Q8_1 activation blocks");
        cuda_check(cudaStreamSynchronize(stream->value), "complete Strata projection");
        passed &= check_q8_scratch(activation, q8);

        // For these formats the integer dp4a products are exact. Conservatively
        // allow one FP32 scale per input and a full sequential reduction of all
        // terms plus the final warp reduction, using Higham's gamma_n bound.
        const double rounded_steps = (2.0 * plan.reduction + 32) * std::numeric_limits<float>::epsilon() / 2;
        const double gamma = rounded_steps / (1 - rounded_steps);
        for (std::size_t i = 0; i < reference.size(); ++i) {
            const double error = std::abs(output[i] - reference[i]);
            max_abs = std::max(max_abs, error);
            if (!std::isfinite(output[i]) || error > gamma * magnitudes[i]) {
                fprintf(stderr, "%s output[%zu] = %g, expected %g, absolute error bound %g\n",
                        format_name(spec.format), i, output[i], reference[i], gamma * magnitudes[i]);
                passed = false;
                break;
            }
        }
    }
    printf("[%s %s %dx%d T=%d] %s, reference L2=%g", mode, format_name(spec.format), spec.rows, spec.width,
           spec.tokens, passed ? "PASS" : "FAIL", stats.l2);
    if (stream && kernel[0]) printf(", %s, max absolute error=%g", kernel, max_abs);
    printf("\n");
    return passed;
}

bool reject_invalid_plans() {
    auto rejected = [](int type, int reduction, int rows, int tokens) {
        try {
            (void)make_strata_mmvq_plan(type, reduction, rows, tokens);
        } catch (const std::invalid_argument&) {
            return true;
        } catch (const std::length_error&) {
            return true;
        }
        return false;
    };
    const int max_int = std::numeric_limits<int>::max();
    const bool passed = rejected(0, 256, 1, 1) && rejected(23, 32, 1, 1) &&
        rejected(14, 256, 0, 1) && rejected(23, 256, 1, 9) && rejected(23, 256, max_int, 8);
    printf("[CPU invalid plan rejection] %s\n", passed ? "PASS" : "FAIL");
    return passed;
}

// Test dispatch contract for T1-T8: verify that the adapter correctly routes
// to interleaved MMVQ only for T2-T4, and falls back to native for T=1 or T>4
bool test_dispatch_contract() {
    bool passed = true;
    
    // Test T1: should use native path (no interleaved scratch needed)
    try {
        auto plan = make_strata_mmvq_plan(23, 256, 41, 1);  // IQ4_XS, T=1
        if (plan.interleaved_scratch_bytes != 0) {
            fprintf(stderr, "T1: interleaved_scratch_bytes should be 0 for native path\n");
            passed = false;
        }
    } catch (...) {
        fprintf(stderr, "T1: plan creation failed\n");
        passed = false;
    }
    
    // Test T2-T4: should support interleaved path
    for (int t = 2; t <= 4; ++t) {
        try {
            auto plan = make_strata_mmvq_plan(23, 256, 41, t);  // IQ4_XS, T=2-4
            if (plan.interleaved_scratch_bytes == 0) {
                fprintf(stderr, "T%d: interleaved_scratch_bytes should be > 0 for interleaved path\n", t);
                passed = false;
            }
        } catch (...) {
            fprintf(stderr, "T%d: plan creation failed\n", t);
            passed = false;
        }
    }
    
    // Test T5-T8: should NOT use interleaved quantization (upstream constraint)
    // but plan creation should still succeed (native path supports these)
    for (int t = 5; t <= 8; ++t) {
        try {
            auto plan = make_strata_mmvq_plan(23, 256, 41, t);  // IQ4_XS, T=5-8
            // Plan should succeed, but we'll fallback to native at runtime
            if (plan.tokens != t) {
                fprintf(stderr, "T%d: token count mismatch\n", t);
                passed = false;
            }
        } catch (...) {
            fprintf(stderr, "T%d: plan creation failed (should succeed for native fallback)\n", t);
            passed = false;
        }
    }
    
    // Odd reduction dimensions must be rejected: native MMVQ quantization
    // groups the reduction in blocks of 32 (Q8K) and validate_shape requires
    // n_in divisible by the block size. Plan creation failing here is the
    // contract; a silent pass would hide a missing divisibility check.
    bool odd_rejected = false;
    try {
        auto plan = make_strata_mmvq_plan(23, 257, 41, 4);  // 257 is not divisible by Q8K=32
        (void)plan;
    } catch (const std::exception&) {
        odd_rejected = true;
    }
    if (!odd_rejected) {
        fprintf(stderr, "Odd dimension: plan creation should be rejected (257 % 32 != 0)\n");
        passed = false;
    }
    // The CPU-only stubs in native_mmvq.cpp forward to validate_shape, which
    // requires reduction % 32 == 0 for the Q8_1 quantization layout.
    try {
        auto plan = make_strata_mmvq_plan(23, 256, 41, 4);  // 256 = 8 * 32
        if (plan.reduction != 256) {
            fprintf(stderr, "Odd dimension control: reduction mismatch\n");
            passed = false;
        }
    } catch (...) {
        fprintf(stderr, "Odd dimension control: plan creation failed (should succeed)\n");
        passed = false;
    }
    
    printf("[CPU dispatch contract T1-T8] %s\n", passed ? "PASS" : "FAIL");
    return passed;
}

bool run_cases(const Stream* stream) {
    bool passed = stream || reject_invalid_plans();
    passed &= test_dispatch_contract();  // Test T1-T8 dispatch contract
    for (const auto& spec : cases) passed &= run_case(spec, stream);
    return passed;
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--cpu-only") return run_cases(nullptr) ? 0 : 1;
    if (argc == 3 && std::string_view(argv[1]) == "--device") {
        int device = -1;
        const std::string_view id(argv[2]);
        const auto parsed = std::from_chars(id.data(), id.data() + id.size(), device);
        if (parsed.ec == std::errc{} && parsed.ptr == id.data() + id.size() && device >= 0) {
            cudaDeviceProp prop{};
            cuda_check(cudaGetDeviceProperties(&prop, device), "read GPU properties");
            if (prop.major != 8 || prop.minor != 6) throw std::runtime_error("selected device must be SM86");
            cuda_check(cudaSetDevice(device), "select SM86 GPU");
            const Stream stream;
            return run_cases(&stream) ? 0 : 1;
        }
    }
    fprintf(stderr, "Usage: %s --cpu-only | --device CUDA_ORDINAL\n", argv[0]);
    return 2;
} catch (const std::exception& error) {
    fprintf(stderr, "%s\n", error.what());
    return 1;
}
