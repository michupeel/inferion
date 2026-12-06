// Inferion Kernel Lab — Model workload definitions for Qwen4-35B-A3B
// Source: qwengine/src/core/model_dims.h @ 93bb63a8dc88311b7d2fa682ee0d9b8169db8065
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace inferion::kernels {

struct ModelDims {
    static constexpr int32_t kHidden = 2048;
    static constexpr int32_t kStreams = 4;
    static constexpr int32_t kStreamHidden = kStreams * kHidden;  // 8192
    static constexpr int32_t kLayers = 40;
    static constexpr int32_t kVocab = 248320;
    static constexpr int32_t kGdnLayers = 30;
    static constexpr int32_t kQsaLayers = 10;
    static constexpr int32_t kGrLowRank = 256;
    static constexpr int32_t kGdnQkHeads = 16;
    static constexpr int32_t kGdnValueHeads = 32;
    static constexpr int32_t kGdnHeadDim = 128;
    static constexpr int32_t kGdnKeyDim = kGdnQkHeads * kGdnHeadDim;       // 2048
    static constexpr int32_t kGdnValueDim = kGdnValueHeads * kGdnHeadDim;  // 4096
    static constexpr int32_t kGdnConvChannels = 2 * kGdnKeyDim + kGdnValueDim;
    static constexpr int32_t kGdnQkvzRows = kGdnConvChannels + kGdnValueDim; // 12288
    static constexpr int32_t kQsaHeads = 16;
    static constexpr int32_t kQsaKvHeads = 2;
    static constexpr int32_t kQsaHeadDim = 256;
    static constexpr int32_t kQsaQProjRows = kQsaHeads * kQsaHeadDim * 2;  // 8192
    static constexpr int32_t kQsaQkvRows = kQsaQProjRows + 2 * kQsaKvHeads * kQsaHeadDim;
    static constexpr int32_t kQsaAttnOut = kQsaHeads * kQsaHeadDim;        // 4096
    static constexpr int32_t kExperts = 256;
    static constexpr int32_t kTopK = 8;
    static constexpr int32_t kExpertInter = 512;
    static constexpr int32_t kRouterRows = kExperts + 1;
    static constexpr int32_t kMaxStepTokens = 8;
};

struct Workload {
    std::string name;
    std::string description;
    int32_t rows, cols, tokens;
    std::string origin;
};

inline std::vector<Workload> get_representative_workloads() {
    return {
        {"decode_gdn_qkv", "GDN QKV (T=1)", ModelDims::kGdnQkvzRows, ModelDims::kStreamHidden, 1, "model_dims.h:kGdnQkvzRows=12288,kStreamHidden=8192"},
        {"decode_gdn_out", "GDN out (T=1)", ModelDims::kStreamHidden, ModelDims::kGdnValueDim, 1, "model_dims.h:kStreamHidden=8192,kGdnValueDim=4096"},
        {"decode_qsa_qkv", "QSA QKV (T=1)", ModelDims::kQsaQkvRows, ModelDims::kStreamHidden, 1, "model_dims.h:kQsaQkvRows=9216,kStreamHidden=8192"},
        {"decode_qsa_out", "QSA out (T=1)", ModelDims::kStreamHidden, ModelDims::kQsaAttnOut, 1, "model_dims.h:kStreamHidden=8192,kQsaAttnOut=4096"},
        {"decode_moe_gate", "MoE router (T=1)", ModelDims::kRouterRows, ModelDims::kStreamHidden, 1, "model_dims.h:kRouterRows=257,kStreamHidden=8192"},
        {"decode_moe_expert_gate", "Expert gate (T=1)", ModelDims::kExpertInter, ModelDims::kStreamHidden, 1, "model_dims.h:kExpertInter=512,kStreamHidden=8192"},
        {"decode_moe_expert_down", "Expert down (T=1)", ModelDims::kStreamHidden, ModelDims::kExpertInter, 1, "model_dims.h:kStreamHidden=8192,kExpertInter=512"},
        {"decode_gr_mix", "GR mix (T=1)", ModelDims::kGrLowRank, ModelDims::kStreamHidden, 1, "model_dims.h:kGrLowRank=256,kStreamHidden=8192"},
        {"verify_gdn_qkv_t4", "GDN QKV (T=4)", ModelDims::kGdnQkvzRows, ModelDims::kStreamHidden, 4, "DFlash2 block_size=8,typical T=4"},
        {"verify_gdn_qkv_t8", "GDN QKV (T=8)", ModelDims::kGdnQkvzRows, ModelDims::kStreamHidden, 8, "DFlash2 max step tokens=8"},
        {"verify_moe_expert_t4", "Expert gate+up (T=4)", ModelDims::kExpertInter*2, ModelDims::kStreamHidden, 4, "Fused gate|up SwiGLU T=4"},
        {"prefill_gdn_qkv", "GDN QKV (prompt)", ModelDims::kGdnQkvzRows, ModelDims::kStreamHidden, 512, "Prefill chunk 512 tokens"},
        {"output_head", "LM head (T=1)", ModelDims::kVocab, ModelDims::kStreamHidden, 1, "model_dims.h:kVocab=248320,kStreamHidden=8192"},
    };
}

inline std::vector<int32_t> get_verification_widths() { return {1, 2, 4, 8, 16, 32, 64}; }

}  // namespace inferion::kernels