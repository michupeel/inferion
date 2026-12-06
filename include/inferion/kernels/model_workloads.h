// Inferion Kernel Lab — Model workload definitions for Qwen4-35B-A3B
// Source: qwengine/src/core/model_dims.h @ 93bb63a8dc88311b7d2fa682ee0d9b8169db8065
// Verified against HuggingFace Qwen/Qwen4-35B-A3B model card (BF16: 56.8B params)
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
    static constexpr float kRmsEps = 1e-6f;
    
    // Layer distribution: QSA every 4th layer (i+1)%4==0, others are GDN
    static constexpr int32_t kAttentionInterval = 4;
    static constexpr int32_t kQsaLayers = 10;   // layers 3,7,11,...,39
    static constexpr int32_t kGdnLayers = 30;   // remaining 30 layers
    
    static constexpr bool is_qsa_layer(int32_t layer) { 
        return (layer + 1) % kAttentionInterval == 0; 
    }
    
    // Gated residual (hyper-connection) mixing
    static constexpr int32_t kGrLowRank = 256;
    static constexpr int32_t kGrLowRankPadded = 256;
    // Gated DeltaNet (GDN) dimensions
    static constexpr int32_t kGdnQkHeads = 16;
    static constexpr int32_t kGdnValueHeads = 32;
    static constexpr int32_t kGdnHeadDim = 128;
    static constexpr int32_t kGdnKeyDim = kGdnQkHeads * kGdnHeadDim;       // 2048
    static constexpr int32_t kGdnValueDim = kGdnValueHeads * kGdnHeadDim;  // 4096
    static constexpr int32_t kGdnConvChannels = 2 * kGdnKeyDim + kGdnValueDim;  // 8192
    static constexpr int32_t kGdnConvWidth = 4;
    static constexpr int32_t kGdnQkvzRows = kGdnConvChannels + kGdnValueDim;     // 12288
    
    // Sparse Attention (QSA) dimensions
    static constexpr int32_t kQsaHeads = 16;
    static constexpr int32_t kQsaKvHeads = 2;
    static constexpr int32_t kQsaHeadDim = 256;
    static constexpr int32_t kQsaRotaryDim = 64;
    static constexpr float kRopeTheta = 1e7f;
    static constexpr int32_t kQsaQProjRows = kQsaHeads * kQsaHeadDim * 2;  // 8192 (query|gate per head)
    static constexpr int32_t kQsaQkvRows = kQsaQProjRows + 2 * kQsaKvHeads * kQsaHeadDim;  // 9216
    static constexpr int32_t kQsaAttnOut = kQsaHeads * kQsaHeadDim;        // 4096
    
    // Indexer for QSA block selection
    static constexpr int32_t kIndexerHeads = 4;
    static constexpr int32_t kIndexerHeadDim = 128;
    static constexpr int32_t kIndexerRows = (kIndexerHeads + 1) * kIndexerHeadDim;  // 640
    static constexpr int32_t kIndexerBlock = 4;
    static constexpr int32_t kIndexerTopBlocks = 512;
    static constexpr int32_t kIndexerRawRing = 16;
    static constexpr int32_t kQsaMaxKeys = kIndexerTopBlocks * kIndexerBlock + kIndexerBlock - 1;  // 2051
    
    // Mixture of Experts (MoE)
    static constexpr int32_t kExperts = 256;
    static constexpr int32_t kTopK = 8;
    static constexpr int32_t kExpertInter = 512;
    static constexpr int32_t kSharedInter = 512;
    static constexpr int32_t kRouterRows = kExperts + 1;  // router | shared-expert gate
    
    // Per-layer n-gram embedding (PLE)
    static constexpr int32_t kPleLayer = 1;
    static constexpr int32_t kPleHeads = 16;
    static constexpr int32_t kPleHeadDim = 128;
    static constexpr int32_t kPleRowBytes = kPleHeadDim;  // 128 bytes FP8 E4M3 per head
    static constexpr int32_t kPleConvTaps = 4;
    static constexpr int32_t kPleConvDilation = 3;
    static constexpr int32_t kPleConvState = (kPleConvTaps - 1) * kPleConvDilation;  // 9
    
    static constexpr int32_t kEosToken = 248044;
    
    // Decode/verify step widths captured as CUDA graphs
    static constexpr int32_t kMaxStepTokens = 8;
    static constexpr int32_t kMaxGraphWidth = 8;
};

struct Workload {
    std::string name;
    std::string description;
    int32_t rows, cols, tokens;
    std::string origin;
    bool skip_in_quick_profile = false;  // Skip in quick profile to save time
};

inline std::vector<Workload> get_representative_workloads() {
    return {
        // GDN projections (30 layers)
        {"decode_gdn_qkv", "GDN QKV projection (T=1)", 
         ModelDims::kGdnQkvzRows, ModelDims::kStreamHidden, 1, 
         "model_dims.h:kGdnQkvzRows=12288,kStreamHidden=8192"},
         
        {"decode_gdn_out", "GDN output projection (T=1)", 
         ModelDims::kStreamHidden, ModelDims::kGdnValueDim, 1, 
         "model_dims.h:kStreamHidden=8192,kGdnValueDim=4096"},
         
        // QSA projections (10 layers)
        {"decode_qsa_qkv", "QSA QKV projection (T=1)", 
         ModelDims::kQsaQkvRows, ModelDims::kStreamHidden, 1, 
         "model_dims.h:kQsaQkvRows=9216,kStreamHidden=8192"},
         
        {"decode_qsa_out", "QSA attention output (T=1)", 
         ModelDims::kStreamHidden, ModelDims::kQsaAttnOut, 1, 
         "model_dims.h:kStreamHidden=8192,kQsaAttnOut=4096"},
         
        // MoE routing and experts
        {"decode_moe_gate", "MoE router gate (T=1)", 
         ModelDims::kRouterRows, ModelDims::kStreamHidden, 1, 
         "model_dims.h:kRouterRows=257,kStreamHidden=8192"},
         
        {"decode_moe_expert_gate", "Expert gate projection (T=1)", 
         ModelDims::kExpertInter, ModelDims::kStreamHidden, 1, 
         "model_dims.h:kExpertInter=512,kStreamHidden=8192"},
        {"decode_moe_expert_down", "Expert down projection (T=1)", 
         ModelDims::kStreamHidden, ModelDims::kExpertInter, 1, 
         "model_dims.h:kStreamHidden=8192,kExpertInter=512"},
         
        // Gated residual mixing
        {"decode_gr_mix", "GR low-rank mix (T=1)", 
         ModelDims::kGrLowRank, ModelDims::kStreamHidden, 1, 
         "model_dims.h:kGrLowRank=256,kStreamHidden=8192"},
         
        // Verification widths for speculative decoding
        {"verify_gdn_qkv_t4", "GDN QKV verification (T=4)", 
         ModelDims::kGdnQkvzRows, ModelDims::kStreamHidden, 4, 
         "DFlash2 block_size=8,typical T=4"},
         
        {"verify_gdn_qkv_t8", "GDN QKV verification (T=8)", 
         ModelDims::kGdnQkvzRows, ModelDims::kStreamHidden, 8, 
         "DFlash2 max step tokens=8"},
         
        {"verify_moe_expert_t4", "Expert gate+up fused (T=4)", 
         ModelDims::kExpertInter*2, ModelDims::kStreamHidden, 4, 
         "Fused gate|up SwiGLU T=4"},
         
        // Prefill workload
        {"prefill_gdn_qkv", "GDN QKV prefill (512 tokens)", 
         ModelDims::kGdnQkvzRows, ModelDims::kStreamHidden, 512, 
         "Prefill chunk 512 tokens"},
         
        // Output head - skip in quick profile due to large vocab size
        {"output_head", "LM head projection (T=1)", 
         ModelDims::kVocab, ModelDims::kStreamHidden, 1, 
         "model_dims.h:kVocab=248320,kStreamHidden=8192", true},
    };
}

inline std::vector<int32_t> get_verification_widths() { 
    return {1, 2, 4, 8, 16, 32, 64}; 
}

// Get workloads appropriate for a given profile
inline std::vector<Workload> get_workloads_for_profile(const std::string& profile) {
    auto all = get_representative_workloads();
    
    if (profile == "quick") {
        // Filter out output_head and large prefill workloads
        std::vector<Workload> filtered;
        for (const auto& w : all) {
            if (!w.skip_in_quick_profile && w.tokens <= 64) {
                filtered.push_back(w);
            }
        }
        return filtered;
    } else if (profile == "standard") {
        // Include most workloads except very large prefill
        std::vector<Workload> filtered;
        for (const auto& w : all) {
            if (!w.skip_in_quick_profile || w.tokens <= 512) {
                filtered.push_back(w);
            }
        }
        return filtered;
    } else {  // thorough
        return all;
    }
}

}  // namespace inferion::kernels