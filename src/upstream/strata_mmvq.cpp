// SPDX-License-Identifier: Apache-2.0
#include "inferion/upstream/strata_mmvq.h"

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"

#include <limits>
#include <stdexcept>

namespace strata::kernels {

// Standalone SM86 uses ordinary CUDA stream ordering. Strata's verify
// recorder owns the PDL policy in its full engine and is not linked here.
bool& pdl_scope() {
    thread_local bool enabled = false;
    return enabled;
}

bool pdl_launch_ok(const void*, cudaStream_t) {
    return false;
}

}  // namespace strata::kernels

namespace inferion::upstream {

static std::size_t float_matrix_bytes(int rows, int columns) {
    if (std::size_t(rows) > std::numeric_limits<std::size_t>::max() / sizeof(float) / columns) {
        throw std::length_error("Strata MMVQ float matrix exceeds size_t");
    }
    return std::size_t(rows) * columns * sizeof(float);
}

StrataMmvqPlan make_strata_mmvq_plan(int ggml_type, int reduction, int rows, int tokens) {
    using namespace strata::kernels;
    if (!native_mmvq_supported(ggml_type) || reduction <= 0 || rows <= 0 || tokens < 1 || tokens > 8) {
        throw std::invalid_argument("Strata MMVQ requires a supported GGML type, positive dimensions and 1-8 tokens");
    }
    const int max_dimension = std::numeric_limits<int>::max() / tokens;
    if (reduction > max_dimension || rows > max_dimension) {
        throw std::length_error("Strata MMVQ activation or output index exceeds int");
    }
    const auto q8_bytes = native_q8_1_bytes(reduction, tokens);
    const auto interleaved_bytes = tokens > 1 ? native_q8_1_il_bytes(reduction, tokens) : 0;
    return {ggml_type, reduction, rows, tokens, native_mmvq_weight_bytes(ggml_type, reduction, rows),
            float_matrix_bytes(reduction, tokens), float_matrix_bytes(rows, tokens), q8_bytes, interleaved_bytes};
}

StrataMmvqKernel enqueue_strata_mmvq(const StrataMmvqPlan& plan, const void* weights, const float* activations,
                        void* q8_scratch, void* interleaved_scratch, float* output, cudaStream_t stream) {
    using namespace strata::kernels;
    if (!stream) throw std::invalid_argument("Strata MMVQ requires an explicit CUDA stream");

    const int type = plan.ggml_type, reduction = plan.reduction, rows = plan.rows, tokens = plan.tokens;
    
    // Check if interleaved quantization supports this width (T2-T4 only per upstream constraint)
    // For T=1 or T>4, fallback to native MMVQ which supports all widths T1-T8
    const bool il_quant_supported = (tokens >= 2 && tokens <= 4);
    const bool use_il = il_quant_supported && 
                        interleaved_scratch != nullptr &&
                        native_mmvq_il_supported(type, tokens, rows);
    
    if (use_il) {
        // Interleaved path: quantize and run interleaved MMVQ kernel
        native_quantize_q8_1_il(activations, q8_scratch, interleaved_scratch, reduction, tokens, stream);
        native_mmvq_il(type, weights, q8_scratch, interleaved_scratch, output, reduction, rows, tokens, stream);
        return StrataMmvqKernel::interleaved;
    }
    
    // Native path: supports T1-T8 for all formats
    native_quantize_q8_1(activations, q8_scratch, reduction, tokens, stream);
    native_mmvq(type, weights, q8_scratch, output, reduction, rows, tokens, stream);
    return StrataMmvqKernel::native;
}

}  // namespace inferion::upstream
