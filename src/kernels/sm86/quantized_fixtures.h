// Shared host fixtures and reference for the quantized Kernel Lab.
#pragma once

#include "inferion/kernels/bench_harness.h"
#include "gemv_q8_0.cuh"
#include "gemv_iq4xs.cuh"
#include "gemv_q4k.cuh"
#include "gemv_q6k.cuh"
#include "gemv_nvfp4.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <type_traits>
#include <random>
#include <stdexcept>

namespace inferion::kernels {

inline constexpr Format quantized_formats[] = {
    Format::Q8_0, Format::IQ4_XS, Format::Q4_K, Format::Q6_K, Format::NVFP4_SW
};
inline constexpr int diagnostic_size = 256;

struct QuantizedTestWeights {
    Format format;
    int rows, cols;
    std::vector<uint8_t> data;
};

inline int quantized_block_elements(Format fmt) {
    switch (fmt) {
        case Format::Q8_0: return QK8_0;
        case Format::IQ4_XS:
        case Format::Q4_K:
        case Format::Q6_K: return QK_K;
        case Format::NVFP4_SW: return QK_NVFP4;
        default: return 0;
    }
}

// The reference fixtures use dyadic scales and bounded integer codes, so weight
// construction is exact in FP32. Count one product plus lane accumulation and
// five shuffle-add rounds for the longest path through the warp kernels.
inline int quantized_fp32_roundings(Format format, int cols, bool warp) {
    if (!warp) return cols + 1;
    const int width = quantized_block_elements(format);
    const int blocks_per_lane = (cols / width + 31) / 32;
    return blocks_per_lane * width + 6;
}

inline QuantizedTestWeights generate_quantized_weights(Format fmt, int rows, int cols, uint32_t seed = 42) {
    QuantizedTestWeights result;
    result.format = fmt;
    result.rows = rows;
    result.cols = cols;

    // Each matrix row starts at a quantization block boundary.
    const int block_elems = quantized_block_elements(fmt);
    if (block_elems == 0 || rows <= 0 || cols <= 0 || cols % block_elems != 0) {
        throw std::invalid_argument("invalid quantized fixture format or dimensions");
    }
    const std::size_t total_elems = static_cast<std::size_t>(rows) * cols;

    std::mt19937 rng(seed);

    // Binary fractions make scale generation independent of host FP contraction.
    switch (fmt) {
        case Format::Q8_0: {
            const std::size_t num_blocks = total_elems / QK8_0;
            result.data.resize(num_blocks * sizeof(block_q8_0));
            for (std::size_t b = 0; b < num_blocks; ++b) {
                block_q8_0 blk{};
                const float scale = (128 + rng() % 640) * 0x1p-13f;
                blk.d = __float2half_rn(scale);
                for (int i = 0; i < QK8_0; ++i) {
                    // Force nonzero codes so the fixture is fully nonzero.
                    int8_t q = static_cast<int8_t>((rng() % 127) + 1);
                    if (rng() & 1) q = static_cast<int8_t>(-q);
                    blk.qs[i] = q;
                }
                std::memcpy(result.data.data() + b * sizeof(blk), &blk, sizeof(blk));
            }
            break;
        }
        case Format::IQ4_XS: {
            const std::size_t num_blocks = total_elems / QK_K;
            result.data.resize(num_blocks * sizeof(block_iq4_xs));
            for (std::size_t b = 0; b < num_blocks; ++b) {
                block_iq4_xs blk{};
                blk.d = __float2half_rn((128 + rng() % 128) * 0x1p-15f);
                // Nonzero signed subgroup scales, with both high bits exercised.
                blk.scales_h = static_cast<uint16_t>(rng() & 0xffff);
                for (int i = 0; i < 4; ++i) {
                    uint8_t lo = static_cast<uint8_t>(1 + (rng() % 15));
                    uint8_t hi = static_cast<uint8_t>(1 + (rng() % 15)) << 4;
                    blk.scales_l[i] = static_cast<uint8_t>(lo | hi);
                }
                for (int i = 0; i < QK_K / 2; ++i) {
                    // Nonzero 4-bit codes on both nibbles.
                    uint8_t lo = static_cast<uint8_t>(1 + (rng() % 15));
                    uint8_t hi = static_cast<uint8_t>(1 + (rng() % 15)) << 4;
                    blk.qs[i] = static_cast<uint8_t>(lo | hi);
                }
                std::memcpy(result.data.data() + b * sizeof(blk), &blk, sizeof(blk));
            }
            break;
        }
        case Format::Q4_K: {
            const std::size_t num_blocks = total_elems / QK_K;
            result.data.resize(num_blocks * sizeof(block_q4_K));
            for (std::size_t b = 0; b < num_blocks; ++b) {
                block_q4_K blk{};
                blk.d = __float2half_rn((128 + rng() % 256) * 0x1p-14f);
                blk.dmin = __float2half_rn((static_cast<int>(rng() % 257) - 128) * 0x1p-14f);
                for (int i = 0; i < K_SCALE_SIZE; ++i) blk.scales[i] = rng() & 0xFF;
                for (int i = 0; i < QK_K / 2; ++i) blk.qs[i] = rng() & 0xFF;
                std::memcpy(result.data.data() + b * sizeof(blk), &blk, sizeof(blk));
            }
            break;
        }
        case Format::Q6_K: {
            const std::size_t num_blocks = total_elems / QK_K;
            result.data.resize(num_blocks * sizeof(block_q6_K));
            for (std::size_t b = 0; b < num_blocks; ++b) {
                block_q6_K blk{};
                blk.d = __float2half_rn((128 + rng() % 128) * 0x1p-17f);
                for (int i = 0; i < QK_K / 2; ++i) blk.ql[i] = rng() & 0xFF;
                for (int i = 0; i < QK_K / 4; ++i) blk.qh[i] = rng() & 0xFF;
                for (int i = 0; i < QK_K / 16; ++i) blk.scales[i] = static_cast<int8_t>(static_cast<int>(rng() % 256) - 128);
                std::memcpy(result.data.data() + b * sizeof(blk), &blk, sizeof(blk));
            }
            break;
        }
        case Format::NVFP4_SW: {
            const std::size_t num_blocks = total_elems / QK_NVFP4;
            result.data.resize(num_blocks * sizeof(block_nvfp4));
            for (std::size_t b = 0; b < num_blocks; ++b) {
                block_nvfp4 blk{};
                // Positive UE4M3 scales below 2 and the full set of E2M1 codes.
                for (auto& scale : blk.d) scale = static_cast<uint8_t>(1 + rng() % 0x3f);
                for (auto& quants : blk.qs) quants = static_cast<uint8_t>(rng() & 0xff);
                std::memcpy(result.data.data() + b * sizeof(blk), &blk, sizeof(blk));
            }
            break;
        }
        default: break;  // Rejected by the block-size check above.
    }
    return result;
}

template<class Block, int BlockElements>
void decode_fixture_blocks(const QuantizedTestWeights& qw, std::vector<float>& output,
                           void (*decode)(const Block*, float*, int)) {
    static_assert(std::is_trivially_copyable_v<Block>);
    const auto blocks = output.size() / BlockElements;
    if (qw.cols % BlockElements != 0 || qw.data.size() != blocks * sizeof(Block)) {
        throw std::invalid_argument("quantized fixture bytes do not match its dimensions");
    }
    for (std::size_t i = 0; i < blocks; ++i) {
        Block block;
        std::memcpy(&block, qw.data.data() + i * sizeof(Block), sizeof(Block));
        decode(&block, output.data() + i * BlockElements, 1);
    }
}

inline std::vector<float> cpu_dequantize(const QuantizedTestWeights& qw) {
    if (qw.rows <= 0 || qw.cols <= 0) throw std::invalid_argument("invalid quantized fixture dimensions");
    std::vector<float> output(static_cast<std::size_t>(qw.rows) * qw.cols);
    switch (qw.format) {
        case Format::Q8_0:     decode_fixture_blocks<block_q8_0, QK8_0>(qw, output, dequantize_q8_0_cpu); break;
        case Format::IQ4_XS:   decode_fixture_blocks<block_iq4_xs, QK_K>(qw, output, dequantize_iq4xs_cpu); break;
        case Format::Q4_K:     decode_fixture_blocks<block_q4_K, QK_K>(qw, output, dequantize_q4k_cpu); break;
        case Format::Q6_K:     decode_fixture_blocks<block_q6_K, QK_K>(qw, output, dequantize_q6k_cpu); break;
        case Format::NVFP4_SW: decode_fixture_blocks<block_nvfp4, QK_NVFP4>(qw, output, dequantize_nvfp4_cpu); break;
        default: throw std::invalid_argument("invalid quantized fixture format");
    }
    return output;
}

inline std::vector<half> generate_fixture_input(int cols, uint32_t seed = 12345) {
    std::vector<half> input(cols);
    std::mt19937 rng(seed);
    for (auto& value : input) {
        const int sample = static_cast<int>(rng() % 2000) - 1000;
        value = __float2half_rn(sample == 0 ? 0.5f : sample / 500.0f);
    }
    return input;
}

// Double-precision CPU reference GEMV.
inline std::vector<double> cpu_reference_gemv(const std::vector<float>& W, const std::vector<half>& x, int rows, int cols,
                                             std::vector<double>* abs_products = nullptr) {
    if (abs_products) abs_products->assign(rows, 0.0);
    std::vector<float> activations(cols);
    for (int c = 0; c < cols; ++c) activations[c] = INFERION_FP16_TO_FP32(x[c]);
    std::vector<double> y(rows, 0.0);
    for (int r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int c = 0; c < cols; ++c) {
            const double term = static_cast<double>(W[static_cast<std::size_t>(r) * cols + c]) * activations[c];
            sum += term;
            if (abs_products) (*abs_products)[r] += std::abs(term);
        }
        y[r] = sum;
    }
    return y;
}

inline bool check_half_conversions() {
    const struct {
        uint16_t bits;
        float value;
    } cases[] = {
        {0x3c00, 1.0f}, {0x3800, 0.5f}, {0x4000, 2.0f}, {0xbc00, -1.0f},
        {0x0001, 0x1p-24f}, {0x8000, -0.0f}, {0x7bff, 65504.0f},
        {0x7c00, std::numeric_limits<float>::infinity()},
    };
    bool passed = true;
    for (const auto& item : cases) {
        const float decoded = INFERION_FP16_TO_FP32(half(__half_raw{item.bits}));
        const auto encoded = static_cast<__half_raw>(__float2half_rn(item.value)).x;
        const bool match = decoded == item.value &&
                           std::signbit(decoded) == std::signbit(item.value) && encoded == item.bits;
        printf("  FP16 0x%04x -> %g -> 0x%04x [%s]\n", unsigned(item.bits), decoded, unsigned(encoded),
               match ? "PASS" : "FAIL");
        passed &= match;
    }
    const bool nan_and_rounding =
        std::isnan(INFERION_FP16_TO_FP32(half(__half_raw{0x7e00}))) &&
        static_cast<__half_raw>(__float2half_rn(1.0f + 0x1p-11f)).x == 0x3c00 &&
        static_cast<__half_raw>(__float2half_rn(1.0f + 3 * 0x1p-11f)).x == 0x3c02;
    printf("  FP16 NaN and round-to-nearest-even [%s]\n", nan_and_rounding ? "PASS" : "FAIL");
    return passed && nan_and_rounding;
}

struct ReferenceStats {
    double l2 = 0.0;
    std::size_t nonzero = 0;
    std::size_t nans = 0;
    std::size_t infinities = 0;

    bool valid() const { return nans == 0 && infinities == 0 && nonzero > 0 && std::isfinite(l2); }
};

template<class T>
ReferenceStats reference_stats(const std::vector<T>& values) {
    ReferenceStats stats;
    double squares = 0.0;
    for (double value : values) {
        stats.nans += std::isnan(value);
        stats.infinities += std::isinf(value);
        stats.nonzero += std::isfinite(value) && value != 0.0;
        squares += value * value;
    }
    stats.l2 = std::sqrt(squares);
    return stats;
}

inline bool write_fixture_bytes(const char* path) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    // Each case contains raw FP16 activations followed by GGML blocks in format order.
    const struct {
        int rows, cols;
        uint32_t weight_seed, input_seed;
    } cases[] = {{diagnostic_size, diagnostic_size, 42, 12345}, {257, 512, 137, 29}};
    for (const auto& item : cases) {
        const auto input = generate_fixture_input(item.cols, item.input_seed);
        file.write(reinterpret_cast<const char*>(input.data()), input.size() * sizeof(half));
        for (const auto fmt : quantized_formats) {
            const auto weights = generate_quantized_weights(fmt, item.rows, item.cols, item.weight_seed);
            file.write(reinterpret_cast<const char*>(weights.data.data()), weights.data.size());
        }
    }
    file.close();
    if (!file) fprintf(stderr, "Could not write fixture bytes to %s\n", path);
    return static_cast<bool>(file);
}

}  // namespace inferion::kernels
