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
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include "model_spec.h"
#include "parser_common.h"
#define XXH_INLINE_ALL
#include "xxhash.h"

namespace kv {
namespace {

constexpr std::uint32_t kNamespaceHashSeed = 5381U;
constexpr std::uint32_t kVllmKernelBlockSize = 128;
constexpr std::uint32_t kSglangCudaDsaPageSize = 64;
constexpr std::uint64_t kMaxProtocolOffset = std::numeric_limits<std::uint32_t>::max();
// Batch LOAD/STORE wire entry packs length in 24 bits (kv_protocol.cc: 0xFFFFFF).
constexpr std::uint64_t kMaxProtocolSliceLength = 0xFFFFFFULL;

std::string FormatNamespaceName(std::string_view baseKvns,
                                std::optional<std::string_view> component = std::nullopt,
                                std::optional<std::uint32_t> ppRank = std::nullopt)
{
    std::string kvns(baseKvns);
    if (component.has_value() && !component->empty()) {
        kvns.push_back('_');
        kvns.append(*component);
    }
    if (ppRank.has_value()) {
        kvns.append("_pp");
        kvns.append(std::to_string(*ppRank));
    }
    return kvns;
}

std::uint64_t AlignUp(std::uint64_t value, std::uint32_t alignment)
{
    if (alignment <= 1) { return value; }
    const std::uint64_t rem = value % alignment;
    return rem == 0 ? value : value + (static_cast<std::uint64_t>(alignment) - rem);
}

struct LayerRange {
    std::uint32_t start{0};
    std::uint32_t end{0};  // exclusive
};

Status SplitLayersByPp(std::uint32_t totalLayers, std::uint32_t ppSize,
                       const std::vector<std::uint32_t>& ppLayerCounts,
                       std::vector<LayerRange>& outRanges)
{
    if (ppSize == 0 || ppSize > totalLayers) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.pp_size must be in [1, num_hidden_layers]");
    }
    outRanges.clear();
    outRanges.reserve(ppSize);

    if (ppSize == 1 && ppLayerCounts.empty()) {
        outRanges.push_back(LayerRange{0, totalLayers});
        return Status::OK();
    }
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

struct VllmDsaMainKvLayout {
    // Per-token byte width of each separate backing tensor per layer.
    // Packed C8/INT8/TurboQuant use 1 fused slice; BF16/FP16 use 2 separate slices (k_nope, k_pe).
    std::vector<std::uint64_t> bytesPerTokenSlices;
};

void AppendTransferSlices(std::uint64_t bytes, std::uint64_t limit,
                          std::vector<std::uint64_t>& outSlices)
{
    while (limit != 0 && bytes > limit) {
        outSlices.push_back(limit);
        bytes -= limit;
    }
    outSlices.push_back(bytes);
}

Status ComputeVllmDsaMainKvLayout(const DsaGeometrySpec& geom, const std::string& kvCacheDtype,
                                  VllmDsaMainKvLayout& outLayout)
{
    outLayout.bytesPerTokenSlices.clear();
    const std::string dtype = ToLower(kvCacheDtype);
    if (dtype == "c8" || dtype == "int8" || dtype == "fp8") {
        const std::uint64_t scaleGroups = geom.kvLoraRank / 128;
        // Single fused tensor: NoPE (1 B) + RoPE (BF16, 2 B) + per-128-dim FP32 scale (4 B).
        outLayout.bytesPerTokenSlices.push_back(
            static_cast<std::uint64_t>(geom.kvLoraRank) +
            static_cast<std::uint64_t>(geom.qkRopeHeadDim) * 2ULL + scaleGroups * 4ULL);
        return Status::OK();
    }
    if (dtype == "turboquant_4bit_nc") {
        // Single fused tensor (attention/utils.py::get_tq_fused_slot_bytes):
        // kv_lora_rank / 2 + qk_rope_head_dim * 2 + 2 = 386 B/token for 512/64.
        outLayout.bytesPerTokenSlices.push_back(
            static_cast<std::uint64_t>(geom.kvLoraRank / 2U) +
            static_cast<std::uint64_t>(geom.qkRopeHeadDim) * 2ULL + 2ULL);
        return Status::OK();
    }
    if (dtype == "bf16" || dtype == "fp16" || dtype == "bfloat16" || dtype == "float16") {
        // vLLM-Ascend SFA BF16/FP16 allocates two distinct backing tensors per layer:
        // k_nope (kv_lora_rank * 2 B/tok) followed by k_pe (qk_rope_head_dim * 2 B/tok).
        outLayout.bytesPerTokenSlices.push_back(static_cast<std::uint64_t>(geom.kvLoraRank) * 2ULL);
        outLayout.bytesPerTokenSlices.push_back(static_cast<std::uint64_t>(geom.qkRopeHeadDim) *
                                                2ULL);
        return Status::OK();
    }
    return Status::Error(StatusCode::UNSUPPORTED,
                         "unsupported vllm_ascend DSA model.kv_cache_dtype: " + kvCacheDtype);
}

Status ComputeVllmDsaIndexerBytesPerToken(const DsaGeometrySpec& geom,
                                          const std::string& kvCacheDtype,
                                          const std::string& indexerKvDtype,
                                          std::uint64_t& outKBytes, std::uint64_t& outScaleBytes)
{
    // vLLM-Ascend chooses indexer quantization independently of the main KV format.
    const auto main = ToLower(kvCacheDtype);
    if (indexerKvDtype.empty() && main != "bf16" && main != "bfloat16" && main != "fp16" &&
        main != "float16") {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "Set model.indexer_kv_dtype to the effective indexer dtype for quantized GLM KV");
    }
    const auto dtype = indexerKvDtype.empty() ? main : ToLower(indexerKvDtype);
    if (dtype == "int8") {
        outKBytes = static_cast<std::uint64_t>(geom.indexHeadDim);  // INT8 (1 B)
        outScaleBytes = 2ULL;                                       // FP16 scale (2 B)
        return Status::OK();
    }
    if (dtype == "fp8") {
        // A5 LI C8 (worker/v2/attn_utils.py): float8_e4m3fn K (1 B) + float32 scale (4 B).
        outKBytes = static_cast<std::uint64_t>(geom.indexHeadDim);
        outScaleBytes = 4ULL;
        return Status::OK();
    }
    if (dtype == "mxfp4" || dtype == "c4") {
        // LI C4: packed 4-bit K (index_head_dim / 2) + UE8M0 scale (index_head_dim / 32).
        outKBytes = static_cast<std::uint64_t>(geom.indexHeadDim / 2U);
        outScaleBytes = static_cast<std::uint64_t>(geom.indexHeadDim / 32U);
        return Status::OK();
    }
    if (dtype == "bf16" || dtype == "fp16" || dtype == "bfloat16" || dtype == "float16") {
        outKBytes = static_cast<std::uint64_t>(geom.indexHeadDim) * 2ULL;
        outScaleBytes = 0ULL;
        return Status::OK();
    }
    return Status::Error(StatusCode::UNSUPPORTED,
                         "unsupported vllm_ascend DSA model.indexer_kv_dtype: " + indexerKvDtype);
}

Status ComputeSglangDsaMainKvBytesPerToken(const DsaGeometrySpec& geom,
                                           const std::string& kvCacheDtype,
                                           const std::string& attentionBackend,
                                           std::uint64_t& outBytes)
{
    const std::string dtype = ToLower(kvCacheDtype);
    const std::string backend = ToLower(attentionBackend);
    // The tag's calculate_mla_kv_cache_dim uses raw FP8 for TRTLLM and when
    // both CUDA consumers use TileLang. The other supported CUDA paths use
    // the scaled cache. "flashmla" is the existing KVClient layout alias.
    const bool rawFp8 = backend == "trtllm" || backend == "tilelang";
    if (!rawFp8 && !backend.empty() && backend != "flashmla" && backend != "flashmla_kv" &&
        backend != "flashmla_auto" && backend != "flashmla_sparse" &&
        backend != "flashmla_sparse_q8" && backend != "flashinfer_sparse_mla" &&
        backend != "triton_sparse_mla" && backend != "fa3") {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "unsupported CUDA SGLang DSA model.sglang.attention_backend: " + attentionBackend);
    }
    if (dtype == "fp8_e4m3" || dtype == "fp8") {
        if (rawFp8) {
            outBytes = static_cast<std::uint64_t>(geom.kvLoraRank) + geom.qkRopeHeadDim;
            return Status::OK();
        }
        const std::uint64_t scaleGroups = geom.kvLoraRank / 128;
        outBytes = static_cast<std::uint64_t>(geom.kvLoraRank) +
                   static_cast<std::uint64_t>(geom.qkRopeHeadDim) * 2ULL + scaleGroups * 4ULL;
        return Status::OK();
    }
    if (dtype == "bf16" || dtype == "fp16" || dtype == "bfloat16" || dtype == "float16") {
        outBytes = (static_cast<std::uint64_t>(geom.kvLoraRank) + geom.qkRopeHeadDim) * 2ULL;
        return Status::OK();
    }
    return Status::Error(StatusCode::UNSUPPORTED,
                         "unsupported sglang DSA model.kv_cache_dtype: " + kvCacheDtype);
}

Status ComputeSglangDsaIndexerBytesPerToken(const DsaGeometrySpec& geom,
                                            const std::string& indexerKvDtype,
                                            std::uint64_t& outBytes)
{
    const std::string dtype = indexerKvDtype.empty() ? "fp8_e4m3" : ToLower(indexerKvDtype);
    if (dtype == "fp8_e4m3" || dtype == "fp8") {
        // sglang v0.5.23 index_key_cache.py::IndexKeyCache._buffer_shape:
        // FP8 E4M3 K (1 B) + FP32 scale per 128 dims (4 B) -> 132 B/token for dim=128.
        const std::uint64_t scaleGroups = geom.indexHeadDim / 128;
        outBytes = static_cast<std::uint64_t>(geom.indexHeadDim) + scaleGroups * 4ULL;
        return Status::OK();
    }
    return Status::Error(StatusCode::UNSUPPORTED,
                         "unsupported sglang DSA model.indexer_kv_dtype: " + indexerKvDtype +
                             " (sglang v0.5.23 IndexKeyCache only supports fp8_e4m3/fp8, "
                             "132 B/token)");
}

std::unordered_set<std::uint32_t> BuildActiveIndexerLayerSet(std::uint32_t numHiddenLayers,
                                                             const VllmEngineSpec& vllmSpec)
{
    std::unordered_set<std::uint32_t> active;
    if (!vllmSpec.indexerLayerIndices.empty()) {
        active.reserve(vllmSpec.indexerLayerIndices.size());
        for (const std::uint32_t layer : vllmSpec.indexerLayerIndices) { active.insert(layer); }
        return active;
    }
    active.reserve(numHiddenLayers);
    for (std::uint32_t layer = 0; layer < numHiddenLayers; ++layer) { active.insert(layer); }
    return active;
}

// -----------------------------------------------------------------------------
// Layer 2: Reusable C++ layout expanders dispatched by (engine, geometry)
// -----------------------------------------------------------------------------

Status ExpandVllmDsa(const ModelGeometrySpec& spec, const DsaGeometrySpec& geom,
                     const KvModelConfig& cfg, std::vector<NamespaceSlicePlan>& outPlans)
{
    if (cfg.baseKvns.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.base_kvns is required");
    }
    if (cfg.blockSize == 0 || cfg.blockSize % kVllmKernelBlockSize != 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "vllm_ascend DSA requires model.block_size as positive multiple of "
                             "128");
    }
    if (cfg.kvCacheDtype.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.kv_cache_dtype is required");
    }
    if (!cfg.useLayerwise && cfg.vllm.layerwiseMaxTransferBytes > 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.vllm.layerwise_max_transfer_bytes is only supported when "
                             "model.use_layerwise=true");
    }

    const auto device = ToLower(cfg.vllm.deviceType);
    if (device != "a2" && device != "a3" && device != "a5") {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "unsupported model.vllm.device_type: " + device);
    }
    const auto mainDtype = ToLower(cfg.kvCacheDtype);
    if (mainDtype == "turboquant_4bit_nc" && device == "a5") {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "turboquant_4bit_nc requires Ascend A2 or A3");
    }
    if ((mainDtype == "fp8" || ToLower(cfg.indexerKvDtype) == "fp8") && device != "a5") {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "vLLM-Ascend FP8 attention requires model.vllm.device_type=a5");
    }
    VllmDsaMainKvLayout mainLayout;
    auto status = ComputeVllmDsaMainKvLayout(geom, cfg.kvCacheDtype, mainLayout);
    if (!status.ok()) { return status; }

    std::uint64_t idxKPerTok = 0;
    std::uint64_t idxScalePerTok = 0;
    status = ComputeVllmDsaIndexerBytesPerToken(geom, cfg.kvCacheDtype, cfg.indexerKvDtype,
                                                idxKPerTok, idxScalePerTok);
    if (!status.ok()) { return status; }

    std::vector<LayerRange> ranges;
    status = SplitLayersByPp(spec.numHiddenLayers, cfg.ppSize, cfg.ppLayerCounts, ranges);
    if (!status.ok()) { return status; }

    const auto activeIndexerLayers = BuildActiveIndexerLayerSet(spec.numHiddenLayers, spec.vllm);
    const std::uint64_t idxKSliceBytes = idxKPerTok * cfg.blockSize;
    const std::uint64_t idxScaleSliceBytes = idxScalePerTok * cfg.blockSize;
    const std::uint64_t maxBytes = cfg.vllm.layerwiseMaxTransferBytes;
    const bool bulkMode = !cfg.useLayerwise;

    // Ascend SFA allocates each component separately, including for multi-page blocks.
    auto appendLayerSlices = [&](bool hasIndexer, std::vector<std::uint64_t>& outSlices) {
        for (const auto perTokBytes : mainLayout.bytesPerTokenSlices) {
            AppendTransferSlices(perTokBytes * cfg.blockSize, maxBytes, outSlices);
        }
        if (hasIndexer) {
            AppendTransferSlices(idxKSliceBytes, maxBytes, outSlices);
            if (idxScaleSliceBytes > 0) {
                AppendTransferSlices(idxScaleSliceBytes, maxBytes, outSlices);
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
        } else if (cfg.ppSize == 1) {
            // vllm-ascend v0.30.0 single-group layerwise PP=1 emits no @pp_rank -> <base>.
            plan.namespaceName = cfg.baseKvns;
        } else {
            // PP>1 emits @pp_rank:<r> -> <base>_pp<r>.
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
            for (std::uint32_t mtp = 0; mtp < cfg.mtpLayers; ++mtp) {
                appendLayerSlices(/*hasIndexer=*/true, plan.sliceLengths);
            }
        }
        outPlans.emplace_back(std::move(plan));
    }
    return Status::OK();
}

Status ExpandSglangDsa(const ModelGeometrySpec& spec, const DsaGeometrySpec& geom,
                       const KvModelConfig& cfg, std::vector<NamespaceSlicePlan>& outPlans)
{
    if (cfg.baseKvns.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.base_kvns is required");
    }
    // sglang v0.5.23 memory_pool.py:5371 enforces 64-token physical pages for CUDA DSA
    // (index_kpool=1, no DCP).
    if (cfg.blockSize != kSglangCudaDsaPageSize) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "sglang CUDA DSA direct_linker requires model.block_size=64");
    }
    if (cfg.kvCacheDtype.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.kv_cache_dtype is required");
    }

    std::uint64_t mainPerTok = 0;
    auto status = ComputeSglangDsaMainKvBytesPerToken(geom, cfg.kvCacheDtype,
                                                      cfg.sglang.attentionBackend, mainPerTok);
    if (!status.ok()) { return status; }

    std::uint64_t draftMainPerTok = mainPerTok;
    if (!cfg.sglang.draftKvDtype.empty()) {
        status = ComputeSglangDsaMainKvBytesPerToken(geom, cfg.sglang.draftKvDtype,
                                                     cfg.sglang.attentionBackend, draftMainPerTok);
        if (!status.ok()) { return status; }
    }

    std::uint64_t idxPerTok = 0;
    status = ComputeSglangDsaIndexerBytesPerToken(geom, cfg.indexerKvDtype, idxPerTok);
    if (!status.ok()) { return status; }

    std::vector<LayerRange> ranges;
    status = SplitLayersByPp(spec.numHiddenLayers, cfg.ppSize, cfg.ppLayerCounts, ranges);
    if (!status.ok()) { return status; }

    const std::uint64_t mainSliceBytes = mainPerTok * cfg.blockSize;
    const std::uint64_t draftMainSliceBytes = draftMainPerTok * cfg.blockSize;
    const std::uint64_t idxSliceBytes = idxPerTok * cfg.blockSize;

    outPlans.clear();
    outPlans.reserve(static_cast<std::size_t>(cfg.ppSize) * 2U);
    for (std::uint32_t ppRank = 0; ppRank < cfg.ppSize; ++ppRank) {
        const std::uint32_t stageLayers = ranges[ppRank].end - ranges[ppRank].start;
        const std::uint32_t stageDraftLayers = (ppRank + 1 == cfg.ppSize) ? cfg.mtpLayers : 0U;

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

}  // namespace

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
        entryMap.gnsid = ComputeNamespaceGnsid(plan.namespaceName);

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
                return Status::Error(
                    StatusCode::INVALID_ARGUMENT,
                    "slice length out of 24-bit protocol limit (1..0xFFFFFF) in '" +
                        plan.namespaceName + "'");
            }
            if (rawOff > kMaxProtocolOffset || asuOff > kMaxProtocolOffset) {
                return Status::Error(
                    StatusCode::INVALID_ARGUMENT,
                    "protocol uint32 offset overflow in '" + plan.namespaceName + "'");
            }

            entryMap.offsetMap.emplace(static_cast<std::uint32_t>(rawOff),
                                       OffsetMapEntry{static_cast<std::uint32_t>(asuOff),
                                                      static_cast<std::uint32_t>(len)});

            const bool isLast = (i + 1 == plan.sliceLengths.size());
            const std::uint64_t step = isLast ? len : AlignUp(len, alignment);
            rawOff += len;
            asuOff += step;
        }

        if (asuOff > kMaxProtocolOffset) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "total value_size exceeds protocol uint32 limit in '" + plan.namespaceName + "'");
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
        for (const std::uint32_t gnsid : orderedGnsids) { outOrdered->push_back(built.at(gnsid)); }
    }
    outByGnsid = std::move(built);
    return Status::OK();
}

Status ComputeKvOffsetMaps(InferenceEngine engine, const KvModelConfig& modelConfig,
                           int offsetAlignmentBytes,
                           std::unordered_map<std::uint32_t, NamespaceOffsetMap>& outByGnsid,
                           std::vector<NamespaceOffsetMap>* outOrdered)
{
    if (offsetAlignmentBytes < 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "client.offset_alignment cannot be negative");
    }

    // Layer 1: resolve built-in model geometry and validate engine capabilities.
    const ModelGeometrySpec* spec = nullptr;
    auto status = ResolveModelSpec(engine, modelConfig, spec);
    if (!status.ok()) { return status; }

    // Layer 2: expand layout slices by (engine, geometry).
    std::vector<NamespaceSlicePlan> plans;
    const auto* dsa = std::get_if<DsaGeometrySpec>(&spec->geometry);
    if (dsa == nullptr) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "Unsupported offset map layout for model " + modelConfig.name);
    }
    status = (engine == InferenceEngine::VLLM_ASCEND)
                 ? ExpandVllmDsa(*spec, *dsa, modelConfig, plans)
                 : ExpandSglangDsa(*spec, *dsa, modelConfig, plans);
    if (!status.ok()) { return status; }

    // Layer 3: build verified full O(1) offset maps and ASU value sizes.
    return BuildOffsetMaps(plans, static_cast<std::uint32_t>(offsetAlignmentBytes), outByGnsid,
                           outOrdered);
}

std::uint32_t ComputeNamespaceGnsid(std::string_view kvns)
{
    return XXH32(kvns.data(), kvns.size(), kNamespaceHashSeed);
}

}  // namespace kv
