// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

namespace inferion::upstream {

// GGML numeric type IDs and validated byte counts for caller-owned buffers.
struct StrataMmvqPlan {
    int ggml_type, reduction, rows, tokens;
    std::size_t weight_bytes, activation_bytes, output_bytes;
    std::size_t q8_scratch_bytes, interleaved_scratch_bytes;
};

StrataMmvqPlan make_strata_mmvq_plan(int ggml_type, int reduction, int rows, int tokens);

enum class StrataMmvqKernel { native, interleaved };

// Device buffers must have the sizes returned by make_strata_mmvq_plan and
// must not overlap. The caller supplies a non-null stream on an SM86 device,
// and owns synchronization, scratch lifetimes and CUDA error handling.
// Activations and output are column-major FP32. Activations must be finite
// and their Q8_1 block scales and sums must fit in FP16.
StrataMmvqKernel enqueue_strata_mmvq(const StrataMmvqPlan& plan, const void* weights, const float* activations,
                        void* q8_scratch, void* interleaved_scratch, float* output, cudaStream_t stream);

}  // namespace inferion::upstream
