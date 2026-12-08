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
constexpr std::uint32_t kDsv4StateRingRows = 32;
constexpr std::uint64_t kMaxProtocolOffset = std::numeric_limits<std::uint32_t>::max();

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
                       const std::vector<std::uint32_t>& ppLayerCounts,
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

    // Default uniform partition matching vLLM get_pp_indices (remainder distributed +1 to front).
    const std::uint32_t base = totalLayers / ppSize;
    const std::uint32_t rem = totalLayers % ppSize;
    std::uint32_t cursor = 0;
    for (std::uint32_t stage = 0; stage < ppSize; ++stage) {
        const std::uint32_t count = base + (stage < rem ? 1U : 0U);
        outRanges.push_back(LayerRange{cursor, cursor + count});
        cursor += count;
    }
    return Status::OK();
}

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

Status ComputeVllmDsaMainKvBytesPerToken(const ModelGeometrySpec& spec, const std::string& kvDtype,
                                         std::uint64_t& outBytes)
{
    if (spec.kvLoraRank == 0 || spec.qkRopeHeadDim == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "DSA model spec requires kv_lora_rank and qk_rope_head_dim");
    }
    const std::string dtype = ToLowerAscii(kvDtype);
    if (dtype == "c8" || dtype == "fp8_e4m3" || dtype == "fp8") {
        if (spec.kvLoraRank % 128 != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "kv_lora_rank must be divisible by 128 for scaled 8-bit KV");
        }
        const std::uint64_t scaleGroups = spec.kvLoraRank / 128;
        // NoPE (1 B) + RoPE (BF16, 2 B) + per-128-dim FP32 scale (4 B).
        outBytes = static_cast<std::uint64_t>(spec.kvLoraRank) +
                   static_cast<std::uint64_t>(spec.qkRopeHeadDim) * 2ULL + scaleGroups * 4ULL;
        return Status::OK();
    }
    if (dtype == "bf16" || dtype == "fp16" || dtype == "bfloat16" || dtype == "float16") {
        outBytes =
            (static_cast<std::uint64_t>(spec.kvLoraRank) + spec.qkRopeHeadDim) * 2ULL;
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
        if (backend == "trtllm") {
            outBytes = static_cast<std::uint64_t>(spec.kvLoraRank) +
                       static_cast<std::uint64_t>(spec.qkRopeHeadDim) * 2ULL;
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
    const std::uint64_t scaleGroups = spec.indexHeadDim / 128;
    const std::string dtype = indexerDtype.empty() ? "fp8_e4m3" : ToLowerAscii(indexerDtype);
    if (dtype == "fp8_e4m3" || dtype == "fp8") {
        // FP8 E4M3 K (1 B) + FP32 scale per 128 dims (4 B) -> 132 B/token for dim=128.
        outBytes = static_cast<std::uint64_t>(spec.indexHeadDim) + scaleGroups * 4ULL;
        return Status::OK();
    }
    if (dtype == "fp4") {
        // FP4 E2M1 K (0.5 B) + UE8M0 scale per 128 dims (4 B) -> 68 B/token for dim=128.
        outBytes = static_cast<std::uint64_t>(spec.indexHeadDim / 2U) + scaleGroups * 4ULL;
        return Status::OK();
    }
    return Status::Error(StatusCode::UNSUPPORTED,
                         "unsupported sglang DSA model.indexer_dtype: " + indexerDtype);
}

std::unordered_set<std::uint32_t> BuildActiveIndexerLayerSet(const ModelGeometrySpec& spec,
                                                             const ModelPathRule& rule)
{
    std::unordered_set<std::uint32_t> active;
    if (!rule.indexerLayerIndices.empty()) {
        for (const std::uint32_t layer : rule.indexerLayerIndices) { active.insert(layer); }
        return active;
    }
    const std::uint32_t count =
        rule.indexerActiveLayers > 0 ? std::min(rule.indexerActiveLayers, spec.numHiddenLayers)
                                     : spec.numHiddenLayers;
    active.reserve(count);
    for (std::uint32_t layer = 0; layer < count; ++layer) { active.insert(layer); }
    return active;
}

// -----------------------------------------------------------------------------
// Layer 2: Transport-path reusable C++ layout expanders
// -----------------------------------------------------------------------------

Status ExpandVllmDsaCommon(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                           const ModelPathRule& rule, bool bulkMode,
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

    std::uint64_t mainPerTok = 0;
    auto status = ComputeVllmDsaMainKvBytesPerToken(spec, cfg.kvDtype, mainPerTok);
    if (!status.ok()) { return status; }

    std::uint64_t idxKPerTok = 0;
    std::uint64_t idxScalePerTok = 0;
    status = ComputeVllmDsaIndexerBytesPerToken(spec, cfg.indexerDtype, idxKPerTok, idxScalePerTok);
    if (!status.ok()) { return status; }

    std::vector<LayerRange> ranges;
    status = SplitLayersByPP(spec.numHiddenLayers, cfg.ppSize, cfg.ppLayerCounts, ranges);
    if (!status.ok()) { return status; }

    const auto activeIndexerLayers = BuildActiveIndexerLayerSet(spec, rule);
    const std::uint64_t mainSliceBytes = mainPerTok * cfg.blockSize;
    const std::uint64_t idxKSliceBytes = idxKPerTok * cfg.blockSize;
    const std::uint64_t idxScaleSliceBytes = idxScalePerTok * cfg.blockSize;
    const std::uint32_t mainStrideSegments =
        cfg.vllm.mainKvStrideSplit ? (cfg.blockSize / kVllmKernelBlockSize) : 1U;
    const std::uint64_t maxBytes = cfg.vllm.layerwiseMaxTransferBytes;

    outPlans.clear();
    outPlans.reserve(cfg.ppSize);
    for (std::uint32_t ppRank = 0; ppRank < cfg.ppSize; ++ppRank) {
        NamespaceSlicePlan plan;
        if (bulkMode) {
            // ChunkPoolKey always emits @pp_rank:<r>@group:0 -> <base>_group0_pp<r>.
            plan.namespaceName = FormatNamespaceName(cfg.baseKvns, "group0", ppRank);
        } else if (cfg.ppSize == 1) {
            // Single-group layerwise PP=1 emits no @group/@pp_rank fields -> <base>.
            plan.namespaceName = cfg.baseKvns;
        } else {
            plan.namespaceName = FormatNamespaceName(cfg.baseKvns, std::nullopt, ppRank);
        }

        const LayerRange range = ranges[ppRank];
        for (std::uint32_t layer = range.start; layer < range.end; ++layer) {
            AppendSegments(mainSliceBytes, mainStrideSegments, maxBytes, plan.sliceLengths);
            if (activeIndexerLayers.find(layer) != activeIndexerLayers.end()) {
                AppendSegments(idxKSliceBytes, 1U, maxBytes, plan.sliceLengths);
                if (idxScaleSliceBytes > 0) {
                    AppendSegments(idxScaleSliceBytes, 1U, maxBytes, plan.sliceLengths);
                }
            }
        }
        outPlans.emplace_back(std::move(plan));
    }
    return Status::OK();
}

Status ExpandVllmDsaLayerwise(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                              const ModelPathRule& rule, std::vector<NamespaceSlicePlan>& outPlans)
{
    return ExpandVllmDsaCommon(spec, cfg, rule, /*bulkMode=*/false, outPlans);
}

Status ExpandVllmDsaBulk(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                         const ModelPathRule& rule, std::vector<NamespaceSlicePlan>& outPlans)
{
    return ExpandVllmDsaCommon(spec, cfg, rule, /*bulkMode=*/true, outPlans);
}

Status ExpandSglangDsaDirectLinker(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                                   const ModelPathRule& /*rule*/,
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
    status = SplitLayersByPP(spec.numHiddenLayers, cfg.ppSize, cfg.ppLayerCounts, ranges);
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

// DeepSeek-V4.1-Flash vLLM-Ascend bulk (use_layerwise=false) multi-group CED layout.
Status ExpandVllmDsv4Bulk(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                          const ModelPathRule& /*rule*/, std::vector<NamespaceSlicePlan>& outPlans)
{
    if (cfg.baseKvns.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.base_kvns is required");
    }
    if (cfg.blockSize != 32 && cfg.blockSize != 64 && cfg.blockSize != 128) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "vllm_ascend deepseek-v4.1-flash requires model.block_size in "
                             "{32, 64, 128}");
    }
    if (spec.compressRatios.size() != spec.numHiddenLayers) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "deepseek-v4.1-flash model-configs.json requires compress_ratios "
                             "matching num_hidden_layers");
    }
    if (spec.kvLoraRank == 0 || spec.indexHeadDim == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "deepseek-v4.1-flash spec requires kv_lora_rank and index_head_dim");
    }

    const std::string hw =
        cfg.vllm.hardwareProfile.empty() ? "a2_a3" : ToLowerAscii(cfg.vllm.hardwareProfile);
    if (hw != "a2_a3" && hw != "a5") {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "unsupported model.vllm.hardware_profile: " +
                                 cfg.vllm.hardwareProfile);
    }

    std::vector<LayerRange> ranges;
    auto status = SplitLayersByPP(spec.numHiddenLayers, cfg.ppSize, cfg.ppLayerCounts, ranges);
    if (!status.ok()) { return status; }

    // Per-token byte sizes matching vllm_ascend/models/deepseek_v41/cache_config.py.
    const bool isA5 = (hw == "a5");
    const std::uint64_t mlaPerRowBytes =
        isA5 ? (static_cast<std::uint64_t>(spec.kvLoraRank / 2U) +
                static_cast<std::uint64_t>(spec.kvLoraRank / 16U) * 2ULL)
             : (static_cast<std::uint64_t>(spec.kvLoraRank) * 2ULL);
    const std::uint64_t idxKPerRowBytes =
        isA5 ? static_cast<std::uint64_t>(spec.indexHeadDim / 2U)
             : static_cast<std::uint64_t>(spec.indexHeadDim);
    const std::uint64_t idxScalePerRowBytes =
        isA5 ? static_cast<std::uint64_t>(spec.indexHeadDim / 32U) : 2ULL;
    const std::uint64_t swaPerTokBytes =
        isA5 ? (static_cast<std::uint64_t>(spec.kvLoraRank) +
                static_cast<std::uint64_t>(spec.kvLoraRank / 32U) * 2ULL)
             : (static_cast<std::uint64_t>(spec.kvLoraRank) * 2ULL);
    const std::uint64_t stateRingSliceBytes =
        static_cast<std::uint64_t>(kDsv4StateRingRows) * spec.kvLoraRank * 2ULL;

    outPlans.clear();
    for (std::uint32_t ppRank = 0; ppRank < cfg.ppSize; ++ppRank) {
        const LayerRange range = ranges[ppRank];
        NamespaceSlicePlan mlaGroup;
        mlaGroup.namespaceName = FormatNamespaceName(cfg.baseKvns, "group0", ppRank);

        NamespaceSlicePlan stateGroup;
        stateGroup.namespaceName = FormatNamespaceName(cfg.baseKvns, "group1", ppRank);

        NamespaceSlicePlan swaGroup;
        swaGroup.namespaceName = FormatNamespaceName(cfg.baseKvns, "group2", ppRank);

        for (std::uint32_t layer = range.start; layer < range.end; ++layer) {
            const std::uint32_t ratio = spec.compressRatios[layer];
            if (ratio == 0) {
                // Pure SWA layer (sliding window attention).
                swaGroup.sliceLengths.push_back(swaPerTokBytes * cfg.blockSize);
                continue;
            }
            // Compressed long-context MLA + Indexer + Compressor circular state ring.
            const std::uint64_t compressedRows = std::max<std::uint64_t>(1ULL, cfg.blockSize);
            mlaGroup.sliceLengths.push_back(mlaPerRowBytes * compressedRows);
            mlaGroup.sliceLengths.push_back(idxKPerRowBytes * compressedRows);
            mlaGroup.sliceLengths.push_back(idxScalePerRowBytes * compressedRows);
            stateGroup.sliceLengths.push_back(stateRingSliceBytes);
        }

        if (!mlaGroup.sliceLengths.empty()) { outPlans.emplace_back(std::move(mlaGroup)); }
        if (!stateGroup.sliceLengths.empty()) { outPlans.emplace_back(std::move(stateGroup)); }
        if (!swaGroup.sliceLengths.empty()) { outPlans.emplace_back(std::move(swaGroup)); }
    }
    return Status::OK();
}

// DeepSeek-V4.1-Flash SGLang Direct Linker multi-pool layout (C1 / C2 / Indexer / SWA).
Status ExpandSglangDsv4DirectLinker(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                                    const ModelPathRule& /*rule*/,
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
    if (ToLowerAscii(cfg.sglang.draftMode) != "none" || cfg.sglang.draftLayers != 0) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "deepseek-v4.1-flash sglang direct_linker currently supports model.sglang.draft_mode="
            "none only; DSpark draft persistence requires per-path verification");
    }
    if (spec.compressRatios.size() != spec.numHiddenLayers) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "deepseek-v4.1-flash model-configs.json requires compress_ratios "
                             "matching num_hidden_layers");
    }

    std::uint64_t kvPerTok = 0;
    auto status =
        ComputeSglangDsaMainKvBytesPerToken(spec, cfg.kvDtype, cfg.sglang.attnBackend, kvPerTok);
    if (!status.ok()) { return status; }

    std::uint64_t idxPerTok = 0;
    status = ComputeSglangDsaIndexerBytesPerToken(spec, cfg.indexerDtype, idxPerTok);
    if (!status.ok()) { return status; }

    std::vector<LayerRange> ranges;
    status = SplitLayersByPP(spec.numHiddenLayers, cfg.ppSize, cfg.ppLayerCounts, ranges);
    if (!status.ok()) { return status; }

    // Identify distinct non-zero compression ratios in ascending order -> C1, C2, ...
    std::vector<std::uint32_t> uniqueRatios;
    for (const std::uint32_t r : spec.compressRatios) {
        if (r > 0 && std::find(uniqueRatios.begin(), uniqueRatios.end(), r) == uniqueRatios.end()) {
            uniqueRatios.push_back(r);
        }
    }
    std::sort(uniqueRatios.begin(), uniqueRatios.end());

    const std::uint64_t kvSliceBytes = kvPerTok * cfg.blockSize;
    const std::uint64_t idxSliceBytes = idxPerTok * cfg.blockSize;

    outPlans.clear();
    for (std::uint32_t ppRank = 0; ppRank < cfg.ppSize; ++ppRank) {
        const LayerRange range = ranges[ppRank];
        for (std::size_t idx = 0; idx < uniqueRatios.size(); ++idx) {
            const std::uint32_t targetRatio = uniqueRatios[idx];
            std::uint32_t layerCount = 0;
            for (std::uint32_t layer = range.start; layer < range.end; ++layer) {
                if (spec.compressRatios[layer] == targetRatio) { ++layerCount; }
            }
            if (layerCount == 0) { continue; }
            const std::string prefix = "c" + std::to_string(idx + 1);
            NamespaceSlicePlan kPlan;
            kPlan.namespaceName = FormatNamespaceName(cfg.baseKvns, prefix + "_k", ppRank);
            kPlan.sliceLengths.assign(layerCount, kvSliceBytes);
            outPlans.emplace_back(std::move(kPlan));

            NamespaceSlicePlan idxPlan;
            idxPlan.namespaceName = FormatNamespaceName(cfg.baseKvns, prefix + "_indexer", ppRank);
            idxPlan.sliceLengths.assign(layerCount, idxSliceBytes);
            outPlans.emplace_back(std::move(idxPlan));
        }

        std::uint32_t swaCount = 0;
        for (std::uint32_t layer = range.start; layer < range.end; ++layer) {
            if (spec.compressRatios[layer] == 0) { ++swaCount; }
        }
        if (swaCount > 0) {
            NamespaceSlicePlan swaPlan;
            swaPlan.namespaceName = FormatNamespaceName(cfg.baseKvns, "swa", ppRank);
            swaPlan.sliceLengths.assign(swaCount, kvSliceBytes);
            outPlans.emplace_back(std::move(swaPlan));
        }
    }
    return Status::OK();
}

using LayoutExpander = Status (*)(const ModelGeometrySpec&, const KvModelConfig&,
                                  const ModelPathRule&, std::vector<NamespaceSlicePlan>&);

const std::unordered_map<std::string, LayoutExpander>& GetLayoutExpanderRegistry()
{
    static const std::unordered_map<std::string, LayoutExpander> kRegistry = {
        {"vllm_dsa_layerwise", &ExpandVllmDsaLayerwise},
        {"vllm_dsa_bulk", &ExpandVllmDsaBulk},
        {"sglang_dsa_direct_linker", &ExpandSglangDsaDirectLinker},
        {"vllm_dsv4_bulk", &ExpandVllmDsv4Bulk},
        {"sglang_dsv4_direct_linker", &ExpandSglangDsv4DirectLinker},
    };
    return kRegistry;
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
            if (len == 0 || len > kMaxProtocolOffset ||
                rawOff > kMaxProtocolOffset || asuOff > kMaxProtocolOffset) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "invalid slice length or protocol offset overflow in '" +
                                         plan.namespaceName + "'");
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

    // Layer 1: resolve whitelisted model geometry & explicit engine transport rule.
    ModelGeometrySpec spec;
    ModelPathRule pathRule;
    auto status = ResolveModelSpec(engine, modelConfig, spec, pathRule, specsFileOverride);
    if (!status.ok()) { return status; }

    // Layer 2: dispatch to the reusable transport-path expander.
    const auto& expanders = GetLayoutExpanderRegistry();
    const auto it = expanders.find(pathRule.rule);
    if (it == expanders.end()) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "no layout expander registered for rule '" + pathRule.rule + "'");
    }

    std::vector<NamespaceSlicePlan> plans;
    status = it->second(spec, modelConfig, pathRule, plans);
    if (!status.ok()) { return status; }

    // Layer 3: build verified full O(1) offset maps and ASU value sizes.
    return BuildOffsetMaps(plans, static_cast<std::uint32_t>(offsetAlignmentBytes), outByGnsid,
                           outOrdered);
}

}  // namespace kv
