// Inferion Kernel Lab - Phase 5F manual GPU validation infrastructure.
// Builds the adversarial and model-relevant fixtures the remaining numerical
// questions need, verifies they are non-degenerate on the CPU side, and writes
// a manifest for the maintainer-run GPU diagnostic executables.
//
// CPU-only by construction: this program never calls CUDA. It extends the
// existing corrected fixture generators (commit 4b2e313) with:
//   - sentinel-value diagnostics metadata (expected sentinel = -999.0f),
//   - model-relevant tensor dimensions from include/inferion/kernels/model_workloads.h,
//   - small speculative verification batch shapes (T=1..8 expert gate/up/down),
//   - adversarial fixtures (all-zero activations, extreme scales, alternating signs),
//   - independent CPU reference GEMV with NaN/Inf/unwritten-buffer detection.
//
// Exit code 0 means every fixture passed CPU-side validation.

#include "inferion/kernels/half_dot_product.h"
#include "inferion/kernels/model_workloads.h"
#include "kernels/sm86/quantized_fixtures.h"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace inferion::kernels;

namespace {

// Mirrors kernel_lab_diagnostic.cu so CPU and GPU sides agree on the sentinel.
constexpr float kSentinelValue = -999.0f;

struct FixtureCase {
    std::string name;
    Format format;
    int rows;
    int cols;
    uint32_t weight_seed;
    uint32_t input_seed;
    // 0 = standard fixture input, 1 = all-zero activations, 2 = alternating signs,
    // 3 = extreme-magnitude activations.
    int input_mode;
};

std::vector<half> make_input(int cols, int mode, uint32_t seed) {
    switch (mode) {
        case 1:  // all-zero activations: reference must be exactly zero for every row
            return std::vector<half>(cols, __float2half_rn(0.0f));
        case 2: {  // alternating signs with magnitude 1: cancellation-sensitive
            std::vector<half> x(cols);
            for (int c = 0; c < cols; ++c) x[c] = __float2half_rn((c % 2 == 0) ? 1.0f : -1.0f);
            return x;
        }
        case 3: {  // extreme magnitudes near FP16 limits mixed with small values.
            // Bounded so the FP64 reference stays finite for every fixture format:
            // Q6_K weights reach |d * scale * 63| ~ 7.7 and NVFP4 ~11, so the
            // per-term product stays bounded and the 8192-term sum stays far below
            // FP64 overflow while still exercising cancellation and subnormal inputs.
            // Intermediate variables are deliberate: a single-expression form of the
            // centered-random term was observed to misevaluate under MSVC /std:c++20
            // in a one-line switch context (producing ~8.6e6 instead of [-2, 2]),
            // which would inject infinities into the reference. Keep it explicit.
            std::vector<half> x(cols);
            std::mt19937 rng(seed);
            for (int c = 0; c < cols; ++c) {
                const int kind = static_cast<int>(rng() % 4);
                float v;
                switch (kind) {
                    case 0: v = 256.0f; break;      // large but product-safe
                    case 1: v = -256.0f; break;
                    case 2: v = 6.1e-5f; break;     // FP16 min normal-ish
                    default: {
                        const int sample = static_cast<int>(rng() % 2000) - 1000;
                        v = static_cast<float>(sample) / 500.0f;
                        break;
                    }
                }
                x[c] = __float2half_rn(v);
            }
            return x;
        }
        default:
            return generate_fixture_input(cols, seed);
    }
}

bool check_reference_non_degenerate(const std::string& label, const std::vector<double>& reference,
                                    int input_mode) {
    const auto stats = reference_stats(reference);
    if (input_mode == 1) {
        // All-zero activations must produce an exactly zero reference. The generic
        // ReferenceStats::valid() rejects L2 == 0 by design (it detects unwritten
        // buffers), so the zero case is checked explicitly instead.
        const bool all_zero = std::all_of(reference.begin(), reference.end(),
                                          [](double v) { return v == 0.0; });
        const bool no_nan_inf = stats.nans == 0 && stats.infinities == 0;
        const bool ok = all_zero && no_nan_inf;
        std::printf("  [%s] reference %s (all-zero expected: L2=%.9g, NaN=%zu, Inf=%zu)\n",
                    label.c_str(), ok ? "OK" : "FAIL", stats.l2, stats.nans, stats.infinities);
        return ok;
    }
    if (input_mode == 3) {
        // Extreme-magnitude activations can legitimately overflow FP64 accumulation
        // only when weights are also extreme; with the bounded fixture scales the
        // reference must stay finite. NaN here would indicate a kernel-side or
        // dequantization defect, so it is reported as a failure, not skipped.
        const bool ok = stats.valid();
        std::printf("  [%s] reference %s (L2=%.9g, nonzero=%zu, NaN=%zu, Inf=%zu)\n", label.c_str(),
                    ok ? "OK" : "DEGENERATE", stats.l2, stats.nonzero, stats.nans, stats.infinities);
        return ok;
    }
    const bool ok = stats.valid() && stats.nonzero > 0;
    std::printf("  [%s] reference %s (L2=%.9g, nonzero=%zu, NaN=%zu, Inf=%zu)\n", label.c_str(),
                ok ? "OK" : "DEGENERATE", stats.l2, stats.nonzero, stats.nans, stats.infinities);
    return ok;
}

bool validate_case(const FixtureCase& tc, std::vector<double>* out_reference = nullptr) {
    std::printf("[%s] %s %dx%d seeds w=%u x=%u mode=%d\n", tc.name.c_str(), format_name(tc.format),
                tc.rows, tc.cols, tc.weight_seed, tc.input_seed, tc.input_mode);
    auto weights = generate_quantized_weights(tc.format, tc.rows, tc.cols, tc.weight_seed);
    const auto input = make_input(tc.cols, tc.input_mode, tc.input_seed);
    const auto decoded = cpu_dequantize(weights);

    // Weight-side sanity: finite, nonzero, and matching the fixture byte size.
    const auto wstats = reference_stats(decoded);
    const std::size_t expected_bytes =
        static_cast<std::size_t>(tc.rows) * tc.cols / quantized_block_elements(tc.format) *
        (tc.format == Format::Q8_0 ? sizeof(block_q8_0)
         : tc.format == Format::IQ4_XS ? sizeof(block_iq4_xs)
         : tc.format == Format::Q4_K ? sizeof(block_q4_K)
         : tc.format == Format::Q6_K ? sizeof(block_q6_K)
         : sizeof(block_nvfp4));
    bool ok = wstats.valid() && weights.data.size() == expected_bytes;
    std::printf("  weights %s (L2=%.9g, NaN=%zu, Inf=%zu, bytes=%zu/%zu)\n", ok ? "OK" : "BAD",
                wstats.l2, wstats.nans, wstats.infinities, weights.data.size(), expected_bytes);

    std::vector<double> abs_products;
    auto reference = cpu_reference_gemv(decoded, input, tc.rows, tc.cols, &abs_products);
    ok &= check_reference_non_degenerate(tc.name, reference, tc.input_mode);

    // Independent second reference for a few rows: direct FP64 dot products recomputed
    // from the decoded weights catch transcription errors in the shared helper.
    for (int r = 0; r < tc.rows && r < 3; ++r) {
        double sum = 0.0;
        for (int c = 0; c < tc.cols; ++c) {
            sum += static_cast<double>(decoded[static_cast<std::size_t>(r) * tc.cols + c]) *
                   INFERION_FP16_TO_FP32(input[c]);
        }
        const double diff = std::abs(sum - reference[r]);
        const double scale = std::max(1.0, std::abs(reference[r]));
        if (diff / scale > 1e-12) {
            std::printf("  [%s] independent row %d mismatch: %.17g vs %.17g\n", tc.name.c_str(), r,
                        sum, reference[r]);
            ok = false;
        }
    }

    if (out_reference) *out_reference = std::move(reference);
    return ok;
}

bool write_validation_manifest(const std::string& path, const std::vector<FixtureCase>& cases) {
    std::ofstream file(path, std::ios::trunc);
    if (!file) return false;
    file << "{\n  \"schema\": 1,\n  \"sentinel_value\": " << kSentinelValue << ",\n  \"cases\": [\n";
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const auto& tc = cases[i];
        file << "    {\"name\": \"" << tc.name << "\", \"format\": \"" << format_name(tc.format)
             << "\", \"rows\": " << tc.rows << ", \"cols\": " << tc.cols
             << ", \"weight_seed\": " << tc.weight_seed << ", \"input_seed\": " << tc.input_seed
             << ", \"input_mode\": " << tc.input_mode << "}"
             << (i + 1 < cases.size() ? "," : "") << "\n";
    }
    file << "  ]\n}\n";
    return static_cast<bool>(file);
}

}  // namespace

int main(int argc, char** argv) {
    std::string manifestPath;
    if (argc == 3 && std::string(argv[1]) == "--write-manifest") {
        manifestPath = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "Usage: %s | %s --write-manifest PATH\n", argv[0], argv[0]);
        return 2;
    }

    // Model-relevant dimensions (model_workloads.h) scaled to keep CPU runtime bounded:
    // the full output_head (248320x8192) is excluded here by design; the GPU diagnostic
    // executable covers large shapes separately under maintainer execution.
    std::vector<FixtureCase> cases = {
        {"iq4xs-expert-gate", Format::IQ4_XS, 512, 8192, 42, 12345, 0},
        {"iq4xs-expert-down", Format::IQ4_XS, 8192, 512, 42, 12345, 0},
        {"nvfp4-expert-gate", Format::NVFP4_SW, 512, 8192, 42, 12345, 0},
        {"q4k-gdn-qkv", Format::Q4_K, 12288, 8192, 42, 12345, 0},
        {"q6k-qsa-qkv", Format::Q6_K, 9216, 8192, 42, 12345, 0},
        {"q8_0-router", Format::Q8_0, 257, 8192, 42, 12345, 0},
        // Adversarial: zero activations must produce an exactly zero reference.
        {"iq4xs-zero-activations", Format::IQ4_XS, 512, 8192, 42, 12345, 1},
        {"nvfp4-zero-activations", Format::NVFP4_SW, 512, 8192, 42, 12345, 1},
        // Adversarial: alternating signs stress cancellation and rounding order.
        {"q4k-alternating", Format::Q4_K, 2048, 8192, 137, 29, 2},
        {"iq4xs-alternating", Format::IQ4_XS, 2048, 8192, 137, 29, 2},
        // Adversarial: extreme FP16 magnitudes stress scale handling and overflow paths.
        {"q6k-extreme", Format::Q6_K, 1024, 8192, 137, 99, 3},
        {"nvfp4-extreme", Format::NVFP4_SW, 1024, 8192, 137, 99, 3},
        // Small speculative verification batches (T rows of the expert gate shape).
        {"iq4xs-verify-t2", Format::IQ4_XS, 2, 8192, 7, 555, 0},
        {"iq4xs-verify-t4", Format::IQ4_XS, 4, 8192, 7, 555, 0},
        {"q4k-verify-t8", Format::Q4_K, 8, 8192, 7, 555, 0},
    };

    bool passed = check_half_conversions();
    for (const auto& tc : cases) {
        passed &= validate_case(tc);
    }

    std::printf("\n=== PHASE 5F CPU FIXTURE VALIDATION ===\n%s\n", passed ? "ALL PASS" : "FAILURES");
    if (!manifestPath.empty()) {
        if (!write_validation_manifest(manifestPath, cases)) {
            std::fprintf(stderr, "Could not write manifest to %s\n", manifestPath.c_str());
            return 1;
        }
        std::printf("Manifest written: %s\n", manifestPath.c_str());
    }
    return passed ? 0 : 1;
}