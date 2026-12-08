/**
 * MIT License
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 * */
#include "kv_offset_map.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include "model_spec_loader.h"
#include "namespace_utils.h"

namespace kv {
namespace {

constexpr std::uint32_t kVllmKernelBlockSize = 128;
constexpr std::uint32_t kDsv4A5IndexFoldRows = 8;
constexpr std::uint64_t kDsv4A5IndexFoldRowBytes = 544;  // 8 * (64 + 4) packed uint8
constexpr std::uint64_t kMaxProtocolOffset = std::numeric_limits<std::uint32_t>::max();
// Batch LOAD/STORE wire entry packs length in 24 bits (kv_protocol.cc: 0xFFFFFF).
constexpr std::uint64_t kMaxProtocolSliceLength = 0xFFFFFFULL;

std::uint64_t CeilAlign64(std::uint64_t value, std::uint64_t align)
{
    return ((value + align - 1ULL) / align) * align;
}

std::string TrimView(std::string_view text)
{
    std::size_t begin = 0;
    while (begin < text.size() &&
           std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }
    std::size_t end = text.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) {
        --end;
    }
    return std::string(text.substr(begin, end - begin));
}

std::string ToLowerAscii(std::string_view text)
{
    std::string out(text);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return out;
}

bool ParseStrictUint64(std::string_view text, std::uint64_t& value)
{
    const std::string trimmed = TrimView(text);
    if (trimmed.empty()) { return false; }
    const auto* end = trimmed.data() + trimmed.size();
    const auto [rest, err] = std::from_chars(trimmed.data(), end, value);
    return err == std::errc{} && rest == end;
}

bool ParseStrictUint32(std::string_view text, std::uint32_t& value)
{
    std::uint64_t parsed = 0;
    if (!ParseStrictUint64(text, parsed) || parsed > std::numeric_limits<std::uint32_t>::max()) {
        return false;
    }
    value = static_cast<std::uint32_t>(parsed);
    return true;
}

bool ParseStrictBool(std::string_view text, bool& value)
{
    const std::string lower = ToLowerAscii(TrimView(text));
    if (lower == "1" || lower == "true") {
        value = true;
        return true;
    }
    if (lower == "0" || lower == "false") {
        value = false;
        return true;
    }
    return false;
}

Status AlignUp64(std::uint64_t value, std::uint32_t alignment, std::uint64_t& out)
{
    if (alignment <= 1) {
        out = value;
        return Status::OK();
    }
    const std::uint64_t rem = value % alignment;
    if (rem == 0) {
        out = value;
        return Status::OK();
    }
    const std::uint64_t pad = static_cast<std::uint64_t>(alignment) - rem;
    if (value > std::numeric_limits<std::uint64_t>::max() - pad) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "uint64 alignment overflow");
    }
    out = value + pad;
    return Status::OK();
}

struct LayerRange {
    std::uint32_t start{0};
    std::uint32_t end{0};  // exclusive
};

Status SplitLayersByPP(std::uint32_t totalLayers, std::uint32_t ppSize,
                       const std::vector<std::uint32_t>& ppLayerCounts, InferenceEngine engine,
                       std::vector<LayerRange>& outRanges)
{
    if (totalLayers == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model has zero hidden layers");
    }
    if (ppSize == 0 || ppSize > totalLayers) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.pp_size must be in [1, num_hidden_layers]");
    }
    outRanges.clear();
    outRanges.reserve(ppSize);

    if (!ppLayerCounts.empty()) {
        if (ppLayerCounts.size() != ppSize) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "model.pp_layer_counts length must match model.pp_size");
        }
        std::uint64_t sum = 0;
        std::uint32_t cursor = 0;
        for (const std::uint32_t count : ppLayerCounts) {
            if (count == 0) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "model.pp_layer_counts entries must be > 0");
            }
            sum += count;
            if (sum > totalLayers) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "sum(model.pp_layer_counts) exceeds num_hidden_layers");
            }
            outRanges.push_back(LayerRange{cursor, cursor + count});
            cursor += count;
        }
        if (sum != totalLayers) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "sum(model.pp_layer_counts) must equal num_hidden_layers");
        }
        return Status::OK();
    }

    const std::uint32_t base = totalLayers / ppSize;
    const std::uint32_t rem = totalLayers % ppSize;
    std::vector<std::uint32_t> counts(ppSize, base);
    if (rem > 0) {
        if (engine == InferenceEngine::SGLANG) {
            // SGLang get_pp_indices (sglang/srt/distributed/utils.py): distribute +1 remainder
            // to the last `rem` stages (e.g. 78/4 -> 19,19,20,20).
            for (std::uint32_t i = 0; i < rem; ++i) { counts[ppSize - rem + i] += 1U; }
        } else {
            // vLLM get_pp_indices (vllm/distributed/utils.py): distribute +1 remainder from
            // partitions[-2] backwards, skipping the last stage (e.g. 78/4 -> 19,20,20,19).
            for (std::uint32_t i = 2; i < rem + 2; ++i) { counts[ppSize - i] += 1U; }
        }
    }
    std::uint32_t cursor = 0;
    for (const std::uint32_t count : counts) {
        outRanges.push_back(LayerRange{cursor, cursor + count});
        cursor += count;
    }
    return Status::OK();
}

struct VllmDsaMainKvLayout {
    // Per-token byte width of each separate backing tensor per layer.
    // Packed C8/INT8/TurboQuant use 1 fused slice; BF16/FP16 use 2 separate slices (k_nope, k_pe).
    std::vector<std::uint64_t> bytesPerTokenSlices;
};

void AppendSegments(std::uint64_t rawBytes, std::uint32_t strideSegments,
                    std::uint64_t maxTransferBytes, std::vector<std::uint64_t>& outSlices)
{
    const std::uint32_t segCount = strideSegments > 1 ? strideSegments : 1U;
    const std::uint64_t perSegBytes = rawBytes / segCount;
    for (std::uint32_t seg = 0; seg < segCount; ++seg) {
        if (maxTransferBytes == 0 || perSegBytes <= maxTransferBytes) {
            outSlices.push_back(perSegBytes);
            continue;
        }
        std::uint64_t remaining = perSegBytes;
        while (remaining > 0) {
            const std::uint64_t chunk = std::min(remaining, maxTransferBytes);
            outSlices.push_back(chunk);
            remaining -= chunk;
        }
    }
}

Status ComputeVllmDsaMainKvLayout(const ModelGeometrySpec& spec, const std::string& kvDtype,
                                  VllmDsaMainKvLayout& outLayout)
{
    if (spec.kvLoraRank == 0 || spec.qkRopeHeadDim == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "DSA model spec requires kv_lora_rank and qk_rope_head_dim");
    }
    outLayout.bytesPerTokenSlices.clear();
    const std::string dtype = ToLowerAscii(kvDtype);
    if (dtype == "c8" || dtype == "int8" || dtype == "fp8_e4m3" || dtype == "fp8") {
        if (spec.kvLoraRank % 128 != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "kv_lora_rank must be divisible by 128 for scaled 8-bit KV");
        }
        const std::uint64_t scaleGroups = spec.kvLoraRank / 128;
        // Single fused tensor: NoPE (1 B) + RoPE (BF16, 2 B) + per-128-dim FP32 scale (4 B).
        outLayout.bytesPerTokenSlices.push_back(
            static_cast<std::uint64_t>(spec.kvLoraRank) +
            static_cast<std::uint64_t>(spec.qkRopeHeadDim) * 2ULL + scaleGroups * 4ULL);
        return Status::OK();
    }
    if (dtype == "turboquant_4bit_nc") {
        if (spec.kvLoraRank % 2 != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "kv_lora_rank must be even for turboquant_4bit_nc");
        }
        // Single fused tensor (attention/utils.py::get_tq_fused_slot_bytes):
        // kv_lora_rank / 2 + qk_rope_head_dim * 2 + 2 = 386 B/token for 512/64.
        outLayout.bytesPerTokenSlices.push_back(
            static_cast<std::uint64_t>(spec.kvLoraRank / 2U) +
            static_cast<std::uint64_t>(spec.qkRopeHeadDim) * 2ULL + 2ULL);
        return Status::OK();
    }
    if (dtype == "bf16" || dtype == "fp16" || dtype == "bfloat16" || dtype == "float16") {
        // vLLM-Ascend SFA BF16/FP16 allocates two distinct backing tensors per layer:
        // k_nope (kv_lora_rank * 2 B/tok) followed by k_pe (qk_rope_head_dim * 2 B/tok).
        outLayout.bytesPerTokenSlices.push_back(static_cast<std::uint64_t>(spec.kvLoraRank) * 2ULL);
        outLayout.bytesPerTokenSlices.push_back(
            static_cast<std::uint64_t>(spec.qkRopeHeadDim) * 2ULL);
        return Status::OK();
    }
    return Status::Error(StatusCode::UNSUPPORTED,
                         "unsupported vllm_ascend DSA model.kv_dtype: " + kvDtype);
}

Status ComputeVllmDsaIndexerBytesPerToken(const ModelGeometrySpec& spec,
                                          const std::string& indexerDtype,
                                          std::uint64_t& outKBytes,
                                          std::uint64_t& outScaleBytes)
{
    if (spec.indexHeadDim == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "DSA model spec requires index_head_dim > 0");
    }
    const std::string dtype = indexerDtype.empty() ? "int8" : ToLowerAscii(indexerDtype);
    if (dtype == "int8") {
        outKBytes = static_cast<std::uint64_t>(spec.indexHeadDim);  // INT8 (1 B)
        outScaleBytes = 2ULL;                                       // FP16 scale (2 B)
        return Status::OK();
    }
    if (dtype == "fp8" || dtype == "fp8_e4m3") {
        // A5 LI C8 (worker/v2/attn_utils.py): float8_e4m3fn K (1 B) + float32 scale (4 B).
        outKBytes = static_cast<std::uint64_t>(spec.indexHeadDim);
        outScaleBytes = 4ULL;
        return Status::OK();
    }
    if (dtype == "mxfp4" || dtype == "c4") {
        if (spec.indexHeadDim % 32 != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "index_head_dim must be divisible by 32 for mxfp4 indexer");
        }
        // LI C4: packed 4-bit K (index_head_dim / 2) + UE8M0 scale (index_head_dim / 32).
        outKBytes = static_cast<std::uint64_t>(spec.indexHeadDim / 2U);
        outScaleBytes = static_cast<std::uint64_t>(spec.indexHeadDim / 32U);
        return Status::OK();
    }
    if (dtype == "bf16" || dtype == "fp16" || dtype == "bfloat16" || dtype == "float16") {
        outKBytes = static_cast<std::uint64_t>(spec.indexHeadDim) * 2ULL;
        outScaleBytes = 0ULL;
        return Status::OK();
    }
    return Status::Error(StatusCode::UNSUPPORTED,
                         "unsupported vllm_ascend DSA model.indexer_dtype: " + indexerDtype);
}

Status ComputeSglangDsaMainKvBytesPerToken(const ModelGeometrySpec& spec,
                                           const std::string& kvDtype,
                                           const std::string& attnBackend,
                                           std::uint64_t& outBytes)
{
    if (spec.kvLoraRank == 0 || spec.qkRopeHeadDim == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "DSA model spec requires kv_lora_rank and qk_rope_head_dim");
    }
    const std::string dtype = ToLowerAscii(kvDtype);
    const std::string backend = attnBackend.empty() ? "flashmla" : ToLowerAscii(attnBackend);
    if (dtype == "fp8_e4m3" || dtype == "fp8") {
        if (backend == "flashmla") {
            if (spec.kvLoraRank % 128 != 0) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "kv_lora_rank must be divisible by 128 for FlashMLA FP8");
            }
            const std::uint64_t scaleGroups = spec.kvLoraRank / 128;
            outBytes = static_cast<std::uint64_t>(spec.kvLoraRank) +
                       static_cast<std::uint64_t>(spec.qkRopeHeadDim) * 2ULL + scaleGroups * 4ULL;
            return Status::OK();
        }
        if (backend == "trtllm" || backend == "prims_ts" || backend == "tilelang") {
            // Raw FP8 MLA cache layout (dsa_backend.py / kv_cache_configurator.py):
            // kv_lora_rank + qk_rope_head_dim = 576 B/token (1 B/elem, no fp8_ds_mla tile scales).
            outBytes = static_cast<std::uint64_t>(spec.kvLoraRank) +
                       static_cast<std::uint64_t>(spec.qkRopeHeadDim);
            return Status::OK();
        }
        return Status::Error(StatusCode::UNSUPPORTED,
                             "unsupported model.sglang.attn_backend: " + attnBackend);
    }
    if (dtype == "bf16" || dtype == "fp16" || dtype == "bfloat16" || dtype == "float16") {
        outBytes = (static_cast<std::uint64_t>(spec.kvLoraRank) + spec.qkRopeHeadDim) * 2ULL;
        return Status::OK();
    }
    return Status::Error(StatusCode::UNSUPPORTED,
                         "unsupported sglang DSA model.kv_dtype: " + kvDtype);
}

Status ComputeSglangDsaIndexerBytesPerToken(const ModelGeometrySpec& spec,
                                            const std::string& indexerDtype,
                                            std::uint64_t& outBytes)
{
    if (spec.indexHeadDim == 0 || spec.indexHeadDim % 128 != 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "DSA model spec requires index_head_dim as positive multiple of 128");
    }
    const std::string dtype = indexerDtype.empty() ? "fp8_e4m3" : ToLowerAscii(indexerDtype);
    if (dtype == "fp8_e4m3" || dtype == "fp8") {
        // FP8 E4M3 K (1 B) + FP32 scale per 128 dims (4 B) -> 132 B/token for dim=128.
        const std::uint64_t scaleGroups = spec.indexHeadDim / 128;
        outBytes = static_cast<std::uint64_t>(spec.indexHeadDim) + scaleGroups * 4ULL;
        return Status::OK();
    }
    if (dtype == "fp4") {
        // FP4 E2M1 K (0.5 B) + 1 B UE8M0 scale per 32 dims -> 64 + 4 = 68 B/token for dim=128.
        outBytes = static_cast<std::uint64_t>(spec.indexHeadDim / 2U) +
                   static_cast<std::uint64_t>(spec.indexHeadDim / 32U);
        return Status::OK();
    }
    return Status::Error(StatusCode::UNSUPPORTED,
                         "unsupported sglang DSA model.indexer_dtype: " + indexerDtype);
}

std::unordered_set<std::uint32_t> BuildActiveIndexerLayerSet(const ModelGeometrySpec& spec,
                                                             const EngineCapabilitySpec& engineSpec)
{
    std::unordered_set<std::uint32_t> active;
    if (!engineSpec.indexerLayerIndices.empty()) {
        active.reserve(engineSpec.indexerLayerIndices.size());
        for (const std::uint32_t layer : engineSpec.indexerLayerIndices) { active.insert(layer); }
        return active;
    }
    active.reserve(spec.numHiddenLayers);
    for (std::uint32_t layer = 0; layer < spec.numHiddenLayers; ++layer) { active.insert(layer); }
    return active;
}

// -----------------------------------------------------------------------------
// Layer 2: Reusable C++ layout expanders dispatched by (engine, spec.arch)
// -----------------------------------------------------------------------------

Status ExpandVllmDsa(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                     const EngineCapabilitySpec& engineSpec,
                     std::vector<NamespaceSlicePlan>& outPlans)
{
    if (cfg.baseKvns.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.base_kvns is required");
    }
    if (cfg.blockSize == 0 || cfg.blockSize % kVllmKernelBlockSize != 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "vllm_ascend DSA requires model.block_size as positive multiple of "
                             "128");
    }
    if (cfg.kvDtype.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.kv_dtype is required");
    }
    if (cfg.vllm.mtpLayers > spec.numNextnPredictLayers) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.vllm.mtp_layers exceeds model num_nextn_predict_layers");
    }
    if (cfg.vllm.kvppSize == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.vllm.kvpp_size must be > 0");
    }
    if (!cfg.vllm.useLayerwise && cfg.vllm.layerwiseMaxTransferBytes > 0) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "model.vllm.layerwise_max_transfer_bytes is only supported when "
            "model.vllm.use_layerwise=true");
    }

    VllmDsaMainKvLayout mainLayout;
    auto status = ComputeVllmDsaMainKvLayout(spec, cfg.kvDtype, mainLayout);
    if (!status.ok()) { return status; }

    std::uint64_t idxKPerTok = 0;
    std::uint64_t idxScalePerTok = 0;
    status = ComputeVllmDsaIndexerBytesPerToken(spec, cfg.indexerDtype, idxKPerTok, idxScalePerTok);
    if (!status.ok()) { return status; }

    std::vector<LayerRange> ranges;
    status = SplitLayersByPP(spec.numHiddenLayers, cfg.ppSize, cfg.ppLayerCounts,
                             InferenceEngine::VLLM_ASCEND, ranges);
    if (!status.ok()) { return status; }

    const auto activeIndexerLayers = BuildActiveIndexerLayerSet(spec, engineSpec);
    const std::uint64_t idxKSliceBytes = idxKPerTok * cfg.blockSize;
    const std::uint64_t idxScaleSliceBytes = idxScalePerTok * cfg.blockSize;
    const std::uint32_t mainStrideSegments =
        cfg.vllm.mainKvStrideSplit ? (cfg.blockSize / kVllmKernelBlockSize) : 1U;
    const std::uint32_t indexerStrideSegments =
        cfg.vllm.indexerStrideSplit ? (cfg.blockSize / kVllmKernelBlockSize) : 1U;
    const std::uint64_t maxBytes = cfg.vllm.layerwiseMaxTransferBytes;
    const bool bulkMode = !cfg.vllm.useLayerwise;

    auto appendLayerSlices = [&](bool hasIndexer, std::vector<std::uint64_t>& outSlices) {
        for (const std::uint64_t perTokBytes : mainLayout.bytesPerTokenSlices) {
            AppendSegments(perTokBytes * cfg.blockSize, mainStrideSegments, maxBytes, outSlices);
        }
        if (hasIndexer) {
            AppendSegments(idxKSliceBytes, indexerStrideSegments, maxBytes, outSlices);
            if (idxScaleSliceBytes > 0) {
                AppendSegments(idxScaleSliceBytes, indexerStrideSegments, maxBytes, outSlices);
            }
        }
    };

    outPlans.clear();
    outPlans.reserve(cfg.ppSize);
    for (std::uint32_t ppRank = 0; ppRank < cfg.ppSize; ++ppRank) {
        NamespaceSlicePlan plan;
        if (bulkMode) {
            // ChunkPoolKey always emits @pp_rank:<r>@group:0 -> <base>_group0_pp<r>.
            plan.namespaceName = FormatNamespaceName(cfg.baseKvns, "group0", ppRank);
        } else if (cfg.ppSize == 1 && cfg.vllm.kvppSize == 1) {
            // Single-group layerwise PP=1 without kvpp emits no @group/@pp_rank -> <base>.
            plan.namespaceName = cfg.baseKvns;
        } else {
            // PP>1 or kvpp_size>1 emits @pp_rank:<r> -> <base>_pp<r>.
            plan.namespaceName = FormatNamespaceName(cfg.baseKvns, std::nullopt, ppRank);
        }

        const LayerRange range = ranges[ppRank];
        for (std::uint32_t layer = range.start; layer < range.end; ++layer) {
            const bool hasIndexer = activeIndexerLayers.find(layer) != activeIndexerLayers.end();
            appendLayerSlices(hasIndexer, plan.sliceLengths);
        }
        // MTP/draft layers reside on the last PP stage and always include an active indexer
        // (patch_deepseek_v2.py::_should_skip_indexer_init returns False for MTP layers).
        if (ppRank + 1 == cfg.ppSize) {
            for (std::uint32_t mtp = 0; mtp < cfg.vllm.mtpLayers; ++mtp) {
                appendLayerSlices(/*hasIndexer=*/true, plan.sliceLengths);
            }
        }
        outPlans.emplace_back(std::move(plan));
    }
    return Status::OK();
}

Status ExpandSglangDsa(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                       const EngineCapabilitySpec& /*engineSpec*/,
                       std::vector<NamespaceSlicePlan>& outPlans)
{
    if (cfg.baseKvns.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.base_kvns is required");
    }
    if (cfg.blockSize == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.block_size must be > 0");
    }
    if (cfg.kvDtype.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.kv_dtype is required");
    }

    const std::string draftMode = ToLowerAscii(cfg.sglang.draftMode);
    if (draftMode == "none") {
        if (cfg.sglang.draftLayers != 0) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "model.sglang.draft_layers must be 0 when model.sglang.draft_mode=none");
        }
    } else if (draftMode == "packed_mtp") {
        if (cfg.sglang.draftLayers == 0) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "model.sglang.draft_layers must be > 0 when model.sglang.draft_mode=packed_mtp");
        }
    } else {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "unsupported model.sglang.draft_mode for DSA direct_linker: " +
                                 cfg.sglang.draftMode);
    }

    std::uint64_t mainPerTok = 0;
    auto status =
        ComputeSglangDsaMainKvBytesPerToken(spec, cfg.kvDtype, cfg.sglang.attnBackend, mainPerTok);
    if (!status.ok()) { return status; }

    std::uint64_t draftMainPerTok = mainPerTok;
    if (draftMode == "packed_mtp" && !cfg.sglang.draftKvDtype.empty()) {
        status = ComputeSglangDsaMainKvBytesPerToken(spec, cfg.sglang.draftKvDtype,
                                                     cfg.sglang.attnBackend, draftMainPerTok);
        if (!status.ok()) { return status; }
    }

    std::uint64_t idxPerTok = 0;
    status = ComputeSglangDsaIndexerBytesPerToken(spec, cfg.indexerDtype, idxPerTok);
    if (!status.ok()) { return status; }

    std::vector<LayerRange> ranges;
    status = SplitLayersByPP(spec.numHiddenLayers, cfg.ppSize, cfg.ppLayerCounts,
                             InferenceEngine::SGLANG, ranges);
    if (!status.ok()) { return status; }

    const std::uint64_t mainSliceBytes = mainPerTok * cfg.blockSize;
    const std::uint64_t draftMainSliceBytes = draftMainPerTok * cfg.blockSize;
    const std::uint64_t idxSliceBytes = idxPerTok * cfg.blockSize;

    outPlans.clear();
    outPlans.reserve(static_cast<std::size_t>(cfg.ppSize) * 2U);
    for (std::uint32_t ppRank = 0; ppRank < cfg.ppSize; ++ppRank) {
        const std::uint32_t stageLayers = ranges[ppRank].end - ranges[ppRank].start;
        const std::uint32_t stageDraftLayers =
            (draftMode == "packed_mtp" && ppRank + 1 == cfg.ppSize) ? cfg.sglang.draftLayers : 0U;

        NamespaceSlicePlan kPlan;
        kPlan.namespaceName = FormatNamespaceName(cfg.baseKvns, "k", ppRank);
        kPlan.sliceLengths.assign(stageLayers, mainSliceBytes);
        for (std::uint32_t d = 0; d < stageDraftLayers; ++d) {
            kPlan.sliceLengths.push_back(draftMainSliceBytes);
        }
        outPlans.emplace_back(std::move(kPlan));

        // Direct Linker retains Indexer pages across all layers (including shared top-k layers).
        NamespaceSlicePlan idxPlan;
        idxPlan.namespaceName = FormatNamespaceName(cfg.baseKvns, "indexer", ppRank);
        idxPlan.sliceLengths.assign(stageLayers + stageDraftLayers, idxSliceBytes);
        outPlans.emplace_back(std::move(idxPlan));
    }
    return Status::OK();
}

// DeepSeek-V4.1-Flash vLLM-Ascend multi-group bulk layout.
// Mirrors vllm_ascend/models/deepseek_v41/cache_config.py and pool_worker.py.
Status ExpandVllmDsv4(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                      const EngineCapabilitySpec& /*engineSpec*/,
                      std::vector<NamespaceSlicePlan>& outPlans)
{
    if (cfg.baseKvns.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.base_kvns is required");
    }
    if (spec.compressRatios.size() != spec.numHiddenLayers) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "deepseek-v4.1-flash model-configs.json requires compress_ratios "
                             "matching num_hidden_layers");
    }
    const std::uint32_t headDim = spec.headDim > 0 ? spec.headDim : spec.kvLoraRank;
    if (headDim == 0 || spec.indexHeadDim == 0 || spec.kvSourceLayerIds.empty()) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "deepseek-v4.1-flash spec requires head_dim, index_head_dim, and kv_source_layer_ids");
    }
    if (cfg.vllm.mtpLayers > spec.numNextnPredictLayers) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.vllm.mtp_layers exceeds model num_nextn_predict_layers");
    }
    if (cfg.vllm.layerwiseMaxTransferBytes > 0) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "model.vllm.layerwise_max_transfer_bytes is not supported for bulk deepseek-v4.1-flash");
    }

    const std::string hw =
        cfg.vllm.hardwareProfile.empty() ? "a2_a3" : ToLowerAscii(cfg.vllm.hardwareProfile);
    if (hw != "a2_a3" && hw != "a5") {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "unsupported model.vllm.hardware_profile: " +
                                 cfg.vllm.hardwareProfile);
    }
    const bool isA5 = (hw == "a5");
    if (isA5 && (headDim % 32U != 0 || spec.indexHeadDim % 32U != 0)) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "a5 hardware_profile requires head_dim and index_head_dim divisible "
                             "by 32");
    }
    const std::uint32_t requiredAlign = isA5 ? kDsv4A5IndexFoldRows : 2U;
    if (cfg.blockSize == 0 || cfg.blockSize % requiredAlign != 0) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            std::string("vllm_ascend deepseek-v4.1-flash requires model.block_size as positive "
                        "multiple of ") +
                std::to_string(requiredAlign) + " for hardware_profile=" + hw);
    }

    std::vector<LayerRange> ranges;
    auto status = SplitLayersByPP(spec.numHiddenLayers, cfg.ppSize, cfg.ppLayerCounts,
                                  InferenceEngine::VLLM_ASCEND, ranges);
    if (!status.ok()) { return status; }

    // Per-row / per-token byte sizes matching vllm_ascend/models/deepseek_v41/cache_config.py.
    const std::uint64_t mlaPerRowBytes =
        isA5 ? (static_cast<std::uint64_t>(headDim / 2U) +
                static_cast<std::uint64_t>(headDim / 16U) * 2ULL)
             : (static_cast<std::uint64_t>(headDim) * 2ULL);
    const std::uint64_t idxKPerRowBytes =
        isA5 ? static_cast<std::uint64_t>(spec.indexHeadDim / 2U)
             : static_cast<std::uint64_t>(spec.indexHeadDim);
    const std::uint64_t idxScalePerRowBytes =
        isA5 ? static_cast<std::uint64_t>(spec.indexHeadDim / 32U) : 2ULL;
    const std::uint64_t idxFoldedSliceBytes =
        static_cast<std::uint64_t>(cfg.blockSize / kDsv4A5IndexFoldRows) * kDsv4A5IndexFoldRowBytes;
    const std::uint64_t swaPerTokBytes =
        isA5 ? (static_cast<std::uint64_t>(headDim) +
                static_cast<std::uint64_t>(headDim / 32U) * 2ULL)
             : (static_cast<std::uint64_t>(headDim) * 2ULL);
    const std::uint64_t swaSliceBytes = swaPerTokBytes * cfg.blockSize;

    // Multi-group hybrid layerwise at PP=1 emits @group:<g> without @pp_rank:
    // (mooncake_layerwise.py::hybrid_block_key); bulk and PP>1 emit both @pp_rank:<r>@group:<g>.
    auto formatGroupNs = [&](std::uint32_t groupId, std::uint32_t ppRank) {
        const std::string groupComp = "group" + std::to_string(groupId);
        if (cfg.vllm.useLayerwise && cfg.ppSize == 1) {
            return FormatNamespaceName(cfg.baseKvns, groupComp, std::nullopt);
        }
        return FormatNamespaceName(cfg.baseKvns, groupComp, ppRank);
    };

    std::vector<std::uint32_t> sortedSources = spec.kvSourceLayerIds;
    std::sort(sortedSources.begin(), sortedSources.end());

    outPlans.clear();
    for (std::uint32_t ppRank = 0; ppRank < cfg.ppSize; ++ppRank) {
        const LayerRange range = ranges[ppRank];
        const std::uint32_t localSwaCount = range.end - range.start;
        const std::uint32_t stageDraftLayers =
            (ppRank + 1 == cfg.ppSize) ? cfg.vllm.mtpLayers : 0U;

        std::vector<std::uint32_t> localFull;
        bool hasLocalState = false;
        for (const std::uint32_t layer : sortedSources) {
            if (layer >= range.start && layer < range.end) {
                localFull.push_back(layer);
                if (spec.compressRatios[layer] > 1U) { hasLocalState = true; }
            }
        }

        if (localFull.empty()) {
            // cache_config.py:166-168, 196-197: SWA-only stage gives each layer its own group.
            if (!cfg.swaBoundedReplay) {
                const std::uint32_t totalSwaGroups = localSwaCount + stageDraftLayers;
                for (std::uint32_t g = 0; g < totalSwaGroups; ++g) {
                    NamespaceSlicePlan plan;
                    plan.namespaceName = formatGroupNs(g, ppRank);
                    plan.sliceLengths.push_back(swaSliceBytes);
                    outPlans.emplace_back(std::move(plan));
                }
            }
            continue;
        }

        // group0: Full-context MLA + Indexer owned ONLY by local kv_source_layer_ids.
        // pool_worker.py:613 sorts layer names lexicographically inside each physical layer:
        //   ".indexer.k_cache" < ".indexer.k_cache_folded" (A5 L20) < ".long_kv_cache".
        NamespaceSlicePlan mlaGroup;
        mlaGroup.namespaceName = formatGroupNs(0U, ppRank);
        for (const std::uint32_t layer : localFull) {
            const std::uint32_t ratio = spec.compressRatios[layer];
            if (ratio == 0 || cfg.blockSize % ratio != 0) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "invalid compress_ratio for kv_source_layer_id " +
                                         std::to_string(layer));
            }
            const std::uint64_t compressedRows = static_cast<std::uint64_t>(cfg.blockSize / ratio);
            mlaGroup.sliceLengths.push_back(idxKPerRowBytes * compressedRows);
            mlaGroup.sliceLengths.push_back(idxScalePerRowBytes * compressedRows);
            if (isA5 && spec.candidateSourceLayerId.has_value() &&
                *spec.candidateSourceLayerId == layer) {
                mlaGroup.sliceLengths.push_back(idxFoldedSliceBytes);
            }
            mlaGroup.sliceLengths.push_back(mlaPerRowBytes * compressedRows);
        }
        outPlans.emplace_back(std::move(mlaGroup));

        // group1 (AscendCircularBufferSpec compressor state) has prefix_cacheable=False in
        // vLLM-Ascend and is never stored/loaded in Mooncake, but it still occupies group_id=1 in
        // kv_cache_groups when ratio>1 state layers exist, so SWA groups start at group2.
        const std::uint32_t swaGroupStart = hasLocalState ? 2U : 1U;
        if (cfg.swaBoundedReplay) { continue; }

        // Target SWA groups: every backbone layer owns an SWA cache, distributed across
        // len(localFull) physical slots and transposed by zip(*swa_columns) (cache_config.py:224).
        const std::size_t numSlots = localFull.size();
        const std::uint32_t numSwaGroups = static_cast<std::uint32_t>(localSwaCount / numSlots);
        for (std::uint32_t g = 0; g < numSwaGroups; ++g) {
            NamespaceSlicePlan swaGroup;
            swaGroup.namespaceName = formatGroupNs(swaGroupStart + g, ppRank);
            swaGroup.sliceLengths.assign(numSlots, swaSliceBytes);
            outPlans.emplace_back(std::move(swaGroup));
        }

        // Optional DSpark draft SWA group (group12 at PP=1 with 3 draft layers).
        if (stageDraftLayers > 0) {
            NamespaceSlicePlan draftGroup;
            draftGroup.namespaceName = formatGroupNs(swaGroupStart + numSwaGroups, ppRank);
            draftGroup.sliceLengths.assign(stageDraftLayers, swaSliceBytes);
            outPlans.emplace_back(std::move(draftGroup));
        }
    }
    return Status::OK();
}

Status ComputeSglangDsv4PageBytes(std::uint32_t headDim, const std::string& kvDtype,
                                  const std::string& attnBackend, std::uint64_t slots,
                                  bool isCompressed, std::uint64_t& outBytes)
{
    const std::string dtype = ToLowerAscii(kvDtype);
    const std::string backend = attnBackend.empty() ? "flashmla" : ToLowerAscii(attnBackend);

    // Matches sglang/kernels/ops/attention/dsv4/kv_layout.py::KVLayout.page_bytes
    // and sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py.
    if (dtype == "v4" || ((dtype == "fp8_e4m3" || dtype == "fp8") && backend == "flashmla")) {
        outBytes = CeilAlign64(slots * 584ULL, 576ULL);
        return Status::OK();
    }
    if (dtype == "v41" || dtype == "v41_new") {
        const bool interleaved = (dtype == "v41_new");
        if (isCompressed) {
            // resolve_compressed_kv_layout defaults to V41_FP4 / V41_FP4_NEW (288 B/tok).
            outBytes = CeilAlign64(slots * 288ULL, interleaved ? 288ULL : 256ULL);
        } else {
            outBytes = CeilAlign64(slots * 528ULL, interleaved ? 528ULL : 512ULL);
        }
        return Status::OK();
    }
    if (dtype == "v41_fp8" || dtype == "v41_fp8_new") {
        const bool interleaved = (dtype == "v41_fp8_new");
        outBytes = CeilAlign64(slots * 528ULL, interleaved ? 528ULL : 512ULL);
        return Status::OK();
    }
    if (dtype == "uniform_fp8" ||
        ((dtype == "fp8_e4m3" || dtype == "fp8") && backend == "trtllm")) {
        outBytes = slots * 512ULL;
        return Status::OK();
    }
    if (dtype == "bf16" || dtype == "bfloat16" || dtype == "fp16" || dtype == "float16") {
        outBytes = slots * static_cast<std::uint64_t>(headDim) * 2ULL;
        return Status::OK();
    }
    if (dtype == "npu_a5" || dtype == "a5_packed") {
        outBytes = slots * 640ULL;
        return Status::OK();
    }
    return Status::Error(StatusCode::UNSUPPORTED,
                         "unsupported sglang deepseek-v4.1-flash model.kv_dtype/attn_backend: " +
                             kvDtype + " / " + backend);
}

// DeepSeek-V4.1-Flash SGLang Direct Linker multi-pool layout.
// Mirrors sglang/srt/mem_cache/deepseek_v4_memory_pool.py, linker_pool_assembler.py, and
// hybrid_pool_assembler.py (_dsv4_low_ratio_regions).
Status ExpandSglangDsv4(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                        const EngineCapabilitySpec& /*engineSpec*/,
                        std::vector<NamespaceSlicePlan>& outPlans)
{
    if (cfg.baseKvns.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.base_kvns is required");
    }
    if (cfg.blockSize == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.block_size must be > 0");
    }
    if (cfg.kvDtype.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.kv_dtype is required");
    }
    if (cfg.ppSize > 1) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "sglang deepseek-v4.1-flash does not support pp_size > 1");
    }
    const std::string draftMode = ToLowerAscii(cfg.sglang.draftMode);
    if (draftMode == "none") {
        if (cfg.sglang.draftLayers != 0) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "model.sglang.draft_layers must be 0 when model.sglang.draft_mode=none");
        }
    } else if (draftMode == "packed_mtp") {
        if (cfg.sglang.draftLayers == 0 || cfg.sglang.draftLayers > spec.numNextnPredictLayers) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "model.sglang.draft_layers must be in [1, num_nextn_predict_layers]");
        }
    } else {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "unsupported model.sglang.draft_mode for deepseek-v4.1-flash: " +
                                 cfg.sglang.draftMode);
    }

    const std::uint32_t headDim = spec.headDim > 0 ? spec.headDim : spec.kvLoraRank;
    if (headDim == 0 || spec.indexHeadDim == 0 || spec.indexHeadDim % 32 != 0 ||
        spec.compressRatios.size() != spec.numHiddenLayers || spec.kvSourceLayerIds.empty()) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "deepseek-v4.1-flash model-configs.json requires head_dim, index_head_dim, "
            "compress_ratios, and kv_source_layer_ids");
    }

    // Group kv_source_layer_ids by distinct non-zero compress_ratio in ascending order
    // (collect_sources_by_ratio: ratio 1 -> [20] (1 layer), ratio 2 -> [2, 8, 14] (3 layers)).
    std::vector<std::uint32_t> uniqueRatios;
    for (const std::uint32_t layer : spec.kvSourceLayerIds) {
        if (layer >= spec.numHiddenLayers) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "kv_source_layer_id out of range in model-configs.json");
        }
        const std::uint32_t r = spec.compressRatios[layer];
        if (r > 0 &&
            std::find(uniqueRatios.begin(), uniqueRatios.end(), r) == uniqueRatios.end()) {
            uniqueRatios.push_back(r);
        }
    }
    std::sort(uniqueRatios.begin(), uniqueRatios.end());

    // SGLang forces FP4 (68 B/compressed_slot for dim=128) for ratio 1/2 indexers.
    const std::uint64_t fp4IdxPerSlot = static_cast<std::uint64_t>(spec.indexHeadDim / 2U) +
                                        static_cast<std::uint64_t>(spec.indexHeadDim / 32U);

    outPlans.clear();
    constexpr std::uint32_t kPpRank = 0U;
    for (const std::uint32_t ratio : uniqueRatios) {
        if (cfg.blockSize % ratio != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "model.block_size must be divisible by compress_ratio " +
                                     std::to_string(ratio));
        }
        std::uint32_t sourceCount = 0;
        for (const std::uint32_t layer : spec.kvSourceLayerIds) {
            if (spec.compressRatios[layer] == ratio) { ++sourceCount; }
        }
        if (sourceCount == 0) { continue; }

        const std::uint64_t compressedSlots = static_cast<std::uint64_t>(cfg.blockSize / ratio);
        std::uint64_t kvSliceBytes = 0;
        auto status = ComputeSglangDsv4PageBytes(headDim, cfg.kvDtype, cfg.sglang.attnBackend,
                                                 compressedSlots, /*isCompressed=*/true,
                                                 kvSliceBytes);
        if (!status.ok()) { return status; }

        const std::string poolPrefix = "deepseek_v4_c" + std::to_string(ratio);
        NamespaceSlicePlan kvPlan;
        kvPlan.namespaceName = FormatNamespaceName(cfg.baseKvns, poolPrefix, kPpRank);
        kvPlan.sliceLengths.assign(sourceCount, kvSliceBytes);
        outPlans.emplace_back(std::move(kvPlan));

        NamespaceSlicePlan idxPlan;
        idxPlan.namespaceName =
            FormatNamespaceName(cfg.baseKvns, poolPrefix + "_indexer", kPpRank);
        idxPlan.sliceLengths.assign(sourceCount, compressedSlots * fp4IdxPerSlot);
        outPlans.emplace_back(std::move(idxPlan));
    }

    // SWA pool: ALL num_hidden_layers target layers (40) + optional packed DSpark draft layers (3).
    // Omitted completely when --enable-encoder-swa-bounded-replay (model.swa_bounded_replay=true).
    if (!cfg.swaBoundedReplay) {
        std::uint64_t swaSliceBytes = 0;
        auto status = ComputeSglangDsv4PageBytes(headDim, cfg.kvDtype, cfg.sglang.attnBackend,
                                                 cfg.blockSize, /*isCompressed=*/false,
                                                 swaSliceBytes);
        if (!status.ok()) { return status; }

        const std::uint32_t draftSwaLayers =
            (draftMode == "packed_mtp") ? cfg.sglang.draftLayers : 0U;
        NamespaceSlicePlan swaPlan;
        swaPlan.namespaceName = FormatNamespaceName(cfg.baseKvns, "swa", kPpRank);
        swaPlan.sliceLengths.assign(spec.numHiddenLayers + draftSwaLayers, swaSliceBytes);
        outPlans.emplace_back(std::move(swaPlan));
    }
    return Status::OK();
}

using LayoutExpander = Status (*)(const ModelGeometrySpec&, const KvModelConfig&,
                                  const EngineCapabilitySpec&, std::vector<NamespaceSlicePlan>&);

LayoutExpander ResolveLayoutExpander(InferenceEngine engine, std::string_view arch)
{
    if (engine == InferenceEngine::VLLM_ASCEND) {
        if (arch == "dsa") { return &ExpandVllmDsa; }
        if (arch == "dsv4") { return &ExpandVllmDsv4; }
        return nullptr;
    }
    if (engine == InferenceEngine::SGLANG) {
        if (arch == "dsa") { return &ExpandSglangDsa; }
        if (arch == "dsv4") { return &ExpandSglangDsv4; }
        return nullptr;
    }
    return nullptr;
}

}  // namespace

Status TryParseModelConfigKey(std::string_view key, std::string_view value,
                              KvModelConfig& modelConfig, ModelConfigParseTracker& tracker,
                              bool& handled)
{
    constexpr std::string_view kModelPrefix = "model.";
    if (key.size() < kModelPrefix.size() || key.substr(0, kModelPrefix.size()) != kModelPrefix) {
        handled = false;
        return Status::OK();
    }
    handled = true;
    tracker.anyModelKey = true;

    constexpr std::string_view kVllmPrefix = "model.vllm.";
    constexpr std::string_view kSglangPrefix = "model.sglang.";
    if (key.size() >= kVllmPrefix.size() && key.substr(0, kVllmPrefix.size()) == kVllmPrefix) {
        tracker.anyVllmKey = true;
    } else if (key.size() >= kSglangPrefix.size() &&
               key.substr(0, kSglangPrefix.size()) == kSglangPrefix) {
        tracker.anySglangKey = true;
    }

    const std::string val = TrimView(value);

    // Common model.* keys.
    if (key == "model.name") {
        modelConfig.name = val;
        return Status::OK();
    }
    if (key == "model.base_kvns") {
        modelConfig.baseKvns = val;
        return Status::OK();
    }
    if (key == "model.block_size") {
        if (!ParseStrictUint32(val, modelConfig.blockSize) || modelConfig.blockSize == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid model.block_size: " + val);
        }
        return Status::OK();
    }
    if (key == "model.kv_dtype") {
        modelConfig.kvDtype = val;
        return Status::OK();
    }
    if (key == "model.indexer_dtype") {
        modelConfig.indexerDtype = val;
        return Status::OK();
    }
    if (key == "model.pp_size") {
        if (!ParseStrictUint32(val, modelConfig.ppSize) || modelConfig.ppSize == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid model.pp_size: " + val);
        }
        return Status::OK();
    }
    if (key == "model.pp_layer_counts") {
        modelConfig.ppLayerCounts.clear();
        if (val.empty()) { return Status::OK(); }
        std::size_t start = 0;
        while (start <= val.size()) {
            const std::size_t comma = val.find(',', start);
            const std::string token = TrimView(
                comma == std::string::npos ? std::string_view(val).substr(start)
                                           : std::string_view(val).substr(start, comma - start));
            std::uint32_t layers = 0;
            if (!ParseStrictUint32(token, layers) || layers == 0) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "invalid model.pp_layer_counts entry: " + token);
            }
            modelConfig.ppLayerCounts.push_back(layers);
            if (comma == std::string::npos) { break; }
            start = comma + 1;
        }
        return Status::OK();
    }
    if (key == "model.tp_size") {
        if (!ParseStrictUint32(val, modelConfig.tpSize) || modelConfig.tpSize == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid model.tp_size: " + val);
        }
        return Status::OK();
    }
    if (key == "model.swa_bounded_replay") {
        if (!ParseStrictBool(val, modelConfig.swaBoundedReplay)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.swa_bounded_replay: " + val);
        }
        return Status::OK();
    }

    // vLLM-Ascend exclusive model.vllm.* keys.
    if (key == "model.vllm.use_layerwise") {
        if (!ParseStrictBool(val, modelConfig.vllm.useLayerwise)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.use_layerwise: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.hardware_profile") {
        modelConfig.vllm.hardwareProfile = val;
        return Status::OK();
    }
    if (key == "model.vllm.mtp_layers") {
        if (!ParseStrictUint32(val, modelConfig.vllm.mtpLayers)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.mtp_layers: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.kvpp_size") {
        if (!ParseStrictUint32(val, modelConfig.vllm.kvppSize) || modelConfig.vllm.kvppSize == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.kvpp_size: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.layerwise_max_transfer_bytes") {
        if (!ParseStrictUint64(val, modelConfig.vllm.layerwiseMaxTransferBytes)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.layerwise_max_transfer_bytes: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.main_kv_stride_split") {
        if (!ParseStrictBool(val, modelConfig.vllm.mainKvStrideSplit)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.main_kv_stride_split: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.indexer_stride_split") {
        if (!ParseStrictBool(val, modelConfig.vllm.indexerStrideSplit)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.indexer_stride_split: " + val);
        }
        return Status::OK();
    }

    // SGLang exclusive model.sglang.* keys.
    if (key == "model.sglang.use_direct_linker") {
        if (!ParseStrictBool(val, modelConfig.sglang.useDirectLinker)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.sglang.use_direct_linker: " + val);
        }
        return Status::OK();
    }
    if (key == "model.sglang.attn_backend") {
        modelConfig.sglang.attnBackend = val;
        return Status::OK();
    }
    if (key == "model.sglang.draft_mode") {
        modelConfig.sglang.draftMode = val;
        return Status::OK();
    }
    if (key == "model.sglang.draft_layers") {
        if (!ParseStrictUint32(val, modelConfig.sglang.draftLayers)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.sglang.draft_layers: " + val);
        }
        return Status::OK();
    }
    if (key == "model.sglang.draft_kv_dtype") {
        modelConfig.sglang.draftKvDtype = val;
        return Status::OK();
    }

    return Status::Error(StatusCode::INVALID_ARGUMENT,
                         "unrecognized model configuration key: " + std::string(key));
}

Status ValidateParsedModelConfig(InferenceEngine engine, const KvModelConfig& modelConfig,
                                 const ModelConfigParseTracker& tracker)
{
    if (!tracker.anyModelKey) { return Status::OK(); }
    if (!modelConfig.Enabled()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.name is required when model.* configuration keys are set");
    }
    if (engine == InferenceEngine::VLLM_ASCEND && tracker.anySglangKey) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.sglang.* keys cannot be set when inference.engine=vllm_ascend");
    }
    if (engine == InferenceEngine::SGLANG && tracker.anyVllmKey) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.vllm.* keys cannot be set when inference.engine=sglang");
    }
    if (engine != InferenceEngine::VLLM_ASCEND && engine != InferenceEngine::SGLANG) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.* layout configuration requires inference.engine=vllm_ascend "
                             "or sglang");
    }
    return Status::OK();
}

Status LoadModelLayoutInputFromFile(const std::string& configPath, InferenceEngine& engine,
                                    int& offsetAlignmentBytes, KvModelConfig& modelConfig)
{
    std::ifstream file(configPath);
    if (!file.is_open()) {
        return Status::Error(StatusCode::NOT_FOUND,
                             "failed to open config file: " + configPath);
    }

    engine = InferenceEngine::GENERIC;
    offsetAlignmentBytes = kAlignmentBytes;
    modelConfig = KvModelConfig{};
    ModelConfigParseTracker tracker;

    std::string line;
    while (std::getline(file, line)) {
        const std::string trimmed = TrimView(line);
        if (trimmed.empty() || trimmed[0] == '#') { continue; }
        const std::size_t eq = trimmed.find('=');
        if (eq == std::string::npos) { continue; }
        const std::string key = TrimView(std::string_view(trimmed).substr(0, eq));
        const std::string val = TrimView(std::string_view(trimmed).substr(eq + 1));

        if (key == "inference.engine") {
            if (val == "vllm_ascend") {
                engine = InferenceEngine::VLLM_ASCEND;
            } else if (val == "sglang") {
                engine = InferenceEngine::SGLANG;
            } else {
                engine = InferenceEngine::GENERIC;
            }
            continue;
        }
        if (key == "client.offset_alignment") {
            const auto* end = val.data() + val.size();
            const auto [rest, err] = std::from_chars(val.data(), end, offsetAlignmentBytes);
            if (err != std::errc{} || rest != end || offsetAlignmentBytes < 0) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "invalid client.offset_alignment: " + val);
            }
            continue;
        }

        bool handled = false;
        auto status = TryParseModelConfigKey(key, val, modelConfig, tracker, handled);
        if (!status.ok()) { return status; }
    }

    auto status = ValidateParsedModelConfig(engine, modelConfig, tracker);
    if (!status.ok()) { return status; }
    if (!modelConfig.Enabled()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.name is not configured in " + configPath);
    }
    return Status::OK();
}

Status BuildOffsetMaps(const std::vector<NamespaceSlicePlan>& plans, std::uint32_t alignment,
                       std::unordered_map<std::uint32_t, NamespaceOffsetMap>& outByGnsid,
                       std::vector<NamespaceOffsetMap>* outOrdered)
{
    if (plans.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "slice plan list cannot be empty");
    }

    std::unordered_map<std::uint32_t, NamespaceOffsetMap> built;
    built.reserve(plans.size());
    std::vector<std::uint32_t> orderedGnsids;
    orderedGnsids.reserve(plans.size());

    for (const auto& plan : plans) {
        if (plan.namespaceName.empty() || plan.sliceLengths.empty()) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "namespace name and slice list must be non-empty");
        }

        NamespaceOffsetMap entryMap;
        entryMap.namespaceName = plan.namespaceName;
        entryMap.gnsid = HashNamespace(plan.namespaceName);

        if (const auto dup = built.find(entryMap.gnsid); dup != built.end()) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "gnsid collision or duplicate namespace: '" + plan.namespaceName +
                                     "' vs '" + dup->second.namespaceName + "'");
        }

        std::uint64_t rawOff = 0;
        std::uint64_t asuOff = 0;
        entryMap.offsetMap.reserve(plan.sliceLengths.size());

        for (std::size_t i = 0; i < plan.sliceLengths.size(); ++i) {
            const std::uint64_t len = plan.sliceLengths[i];
            if (len == 0 || len > kMaxProtocolSliceLength) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "slice length out of 24-bit protocol limit (1..0xFFFFFF) in '" +
                                         plan.namespaceName + "'");
            }
            if (rawOff > kMaxProtocolOffset || asuOff > kMaxProtocolOffset) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "protocol uint32 offset overflow in '" + plan.namespaceName +
                                         "'");
            }

            const bool inserted =
                entryMap.offsetMap
                    .emplace(static_cast<std::uint32_t>(rawOff),
                             OffsetMapEntry{static_cast<std::uint32_t>(asuOff),
                                            static_cast<std::uint32_t>(len)})
                    .second;
            if (!inserted) {
                return Status::Error(StatusCode::INTERNAL_ERROR,
                                     "duplicate raw offset in '" + plan.namespaceName + "'");
            }

            const bool isLast = (i + 1 == plan.sliceLengths.size());
            std::uint64_t step = len;
            if (!isLast && alignment > 1) {
                auto alignStatus = AlignUp64(len, alignment, step);
                if (!alignStatus.ok()) { return alignStatus; }
            }
            if (rawOff > std::numeric_limits<std::uint64_t>::max() - len ||
                asuOff > std::numeric_limits<std::uint64_t>::max() - step) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "uint64 offset accumulation overflow in '" +
                                         plan.namespaceName + "'");
            }
            rawOff += len;
            asuOff += step;
        }

        if (asuOff > kMaxProtocolOffset) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "total value_size exceeds protocol uint32 limit in '" +
                                     plan.namespaceName + "'");
        }

        entryMap.rawTotalBytes = static_cast<std::size_t>(rawOff);
        entryMap.valueSizeBytes = static_cast<std::size_t>(asuOff);
        // Keep offsetMap populated even when isIdentity == true so hot-path checks remain uniform.
        entryMap.isIdentity = (asuOff == rawOff);

        orderedGnsids.push_back(entryMap.gnsid);
        built.emplace(entryMap.gnsid, std::move(entryMap));
    }

    if (outOrdered != nullptr) {
        outOrdered->clear();
        outOrdered->reserve(orderedGnsids.size());
        for (const std::uint32_t gnsid : orderedGnsids) {
            outOrdered->push_back(built.at(gnsid));
        }
    }
    outByGnsid = std::move(built);
    return Status::OK();
}

Status ComputeKvOffsetMaps(InferenceEngine engine, const KvModelConfig& modelConfig,
                           int offsetAlignmentBytes,
                           std::unordered_map<std::uint32_t, NamespaceOffsetMap>& outByGnsid,
                           std::vector<NamespaceOffsetMap>* outOrdered,
                           const std::string& specsFileOverride)
{
    if (offsetAlignmentBytes < 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "client.offset_alignment cannot be negative");
    }

    // Layer 1: resolve whitelisted model architecture, geometry, and engine capabilities.
    ModelGeometrySpec spec;
    EngineCapabilitySpec engineSpec;
    auto status = ResolveModelSpec(engine, modelConfig, spec, engineSpec, specsFileOverride);
    if (!status.ok()) { return status; }

    // Layer 2: dispatch cleanly by (engine, spec.arch) to reusable C++ expander.
    const LayoutExpander expander = ResolveLayoutExpander(engine, spec.arch);
    if (expander == nullptr) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "no layout expander registered for arch '" + spec.arch + "'");
    }

    std::vector<NamespaceSlicePlan> plans;
    status = expander(spec, modelConfig, engineSpec, plans);
    if (!status.ok()) { return status; }

    // Layer 3: build verified full O(1) offset maps and ASU value sizes.
    return BuildOffsetMaps(plans, static_cast<std::uint32_t>(offsetAlignmentBytes), outByGnsid,
                           outOrdered);
}

Status InitModelOffsetMaps(const KvClientConfig& config,
                           std::unordered_map<std::uint32_t, std::size_t>& valueSizesByGnsid,
                           std::unordered_map<std::uint32_t, NamespaceOffsetMap>& outOffsetMaps,
                           const std::string& specsFileOverride)
{
    outOffsetMaps.clear();
    if (!config.modelConfig.Enabled()) { return Status::OK(); }

    auto layoutStatus =
        ComputeKvOffsetMaps(config.keyResolution.engine, config.modelConfig,
                            config.offsetAlignmentBytes, outOffsetMaps, nullptr, specsFileOverride);
    if (!layoutStatus.ok()) { return layoutStatus; }

    for (const auto& [gnsid, nsMap] : outOffsetMaps) {
        auto [it, inserted] = valueSizesByGnsid.emplace(gnsid, nsMap.valueSizeBytes);
        if (!inserted && it->second != nsMap.valueSizeBytes) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "configured namespace_value_sizes mismatches computed model layout size for '" +
                    nsMap.namespaceName + "': configured=" + std::to_string(it->second) +
                    " computed=" + std::to_string(nsMap.valueSizeBytes));
        }
    }

    // SGLang MooncakeStore.__init__ unconditionally writes/reads a 4096-byte warmup object on
    // baseKvns (no _cp/_pp/_pool suffix). Register passthrough automatically when not overridden.
    if (config.keyResolution.engine == InferenceEngine::SGLANG &&
        !config.modelConfig.baseKvns.empty()) {
        constexpr std::size_t kSglangWarmupObjectBytes = 4096U;
        valueSizesByGnsid.emplace(HashNamespace(config.modelConfig.baseKvns),
                                  kSglangWarmupObjectBytes);
    }
    return Status::OK();
}

Status OffsetMapAligner::AlignEntry(std::uint32_t gnsid, std::uint32_t& offset,
                                    std::uint64_t length)
{
    if (offsetMaps == nullptr) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "offset maps are not configured");
    }
    if (!hasCachedGnsid || gnsid != lastGnsid) {
        lastGnsid = gnsid;
        hasCachedGnsid = true;
        activeMap = nullptr;
        passthroughLimit = 0;
        if (const auto nsIt = offsetMaps->find(lastGnsid); nsIt != offsetMaps->end()) {
            activeMap = &nsIt->second;
        } else if (valueSizes != nullptr) {
            if (const auto szIt = valueSizes->find(lastGnsid); szIt != valueSizes->end()) {
                // Allow manually configured non-model namespaces (e.g., SGLang warmup
                // default:4096) to pass through when accessed as a single whole object.
                passthroughLimit = szIt->second;
            }
        }
    }

    if (activeMap == nullptr) {
        if (passthroughLimit > 0 && offset == 0 && length > 0 &&
            length <= kMaxProtocolSliceLength && length <= passthroughLimit) {
            return Status::OK();
        }
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "offset map not configured for gnsid=" + std::to_string(lastGnsid));
    }

    const auto offIt = activeMap->offsetMap.find(offset);
    if (offIt == activeMap->offsetMap.end()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "raw offset not found in offset map: offset=" +
                                 std::to_string(offset) + " gnsid=" + std::to_string(lastGnsid));
    }
    if (length != offIt->second.expectedLength) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "slice length mismatch with offset map: length=" +
                                 std::to_string(length) + " expected=" +
                                 std::to_string(offIt->second.expectedLength));
    }
    if (!activeMap->isIdentity) { offset = offIt->second.asuOffset; }
    return Status::OK();
}

}  // namespace kv
