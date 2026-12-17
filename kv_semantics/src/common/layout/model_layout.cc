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
#include "model_layout.h"
#include <algorithm>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include "model_spec.h"
namespace kv {
namespace {

constexpr std::uint32_t kVllmKernelBlockSize = 128;
constexpr std::size_t kSglangWarmupObjectBytes = 4096U;
constexpr std::uint32_t kSglangCudaDsaPageSize = 64;
constexpr std::uint32_t kSglangCudaDsv4PageSize = 256;
constexpr std::uint32_t kDsv4A5IndexFoldRows = 8;
constexpr std::uint64_t kDsv4A5IndexFoldRowBytes = 544;  // 8 * (64 + 4) packed uint8
constexpr std::uint64_t kMaxProtocolOffset = std::numeric_limits<std::uint32_t>::max();

std::string FormatNamespaceName(std::string_view baseKvns, std::string_view component,
                                std::uint32_t ppRank)
{
    std::string kvns(baseKvns);
    if (!component.empty()) {
        kvns.push_back('_');
        kvns.append(component);
    }
    kvns.append("_pp");
    kvns.append(std::to_string(ppRank));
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

std::vector<LayerRange> SplitLayersByPp(std::uint32_t totalLayers,
                                        const std::vector<std::uint32_t>& ppLayerCounts)
{
    if (ppLayerCounts.empty()) {
        return {
            {0, totalLayers}
        };
    }
    std::vector<LayerRange> ranges;
    ranges.reserve(ppLayerCounts.size());
    std::uint32_t cursor = 0;
    for (const auto count : ppLayerCounts) {
        ranges.push_back({cursor, cursor + count});
        cursor += count;
    }
    return ranges;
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

Status ComputeVllmDsaMainKvLayout(const DsaGeometrySpec& geom, CacheDtype dtype,
                                  VllmDsaMainKvLayout& outLayout)
{
    if (dtype == CacheDtype::C8 || dtype == CacheDtype::INT8 || dtype == CacheDtype::FP8) {
        const std::uint64_t scaleGroups = geom.kvLoraRank / 128;
        // Single fused tensor: NoPE (1 B) + RoPE (BF16, 2 B) + per-128-dim FP32 scale (4 B).
        outLayout.bytesPerTokenSlices.push_back(
            static_cast<std::uint64_t>(geom.kvLoraRank) +
            static_cast<std::uint64_t>(geom.qkRopeHeadDim) * 2ULL + scaleGroups * 4ULL);
        return Status::OK();
    }
    if (dtype == CacheDtype::TURBOQUANT_4BIT_NC) {
        // Single fused tensor (attention/utils.py::get_tq_fused_slot_bytes):
        // kv_lora_rank / 2 + qk_rope_head_dim * 2 + 2 = 386 B/token for 512/64.
        outLayout.bytesPerTokenSlices.push_back(
            static_cast<std::uint64_t>(geom.kvLoraRank / 2U) +
            static_cast<std::uint64_t>(geom.qkRopeHeadDim) * 2ULL + 2ULL);
        return Status::OK();
    }
    if (dtype == CacheDtype::BF16 || dtype == CacheDtype::FP16) {
        // vLLM-Ascend SFA BF16/FP16 allocates two distinct backing tensors per layer:
        // k_nope (kv_lora_rank * 2 B/tok) followed by k_pe (qk_rope_head_dim * 2 B/tok).
        outLayout.bytesPerTokenSlices.push_back(static_cast<std::uint64_t>(geom.kvLoraRank) * 2ULL);
        outLayout.bytesPerTokenSlices.push_back(static_cast<std::uint64_t>(geom.qkRopeHeadDim) *
                                                2ULL);
        return Status::OK();
    }
    return Status::Error(StatusCode::UNSUPPORTED,
                         "unsupported vllm_ascend DSA model.kv_cache_dtype (expected bf16, fp16, "
                         "int8, c8, fp8 or turboquant_4bit_nc)");
}

Status ComputeVllmDsaIndexerBytesPerToken(const DsaGeometrySpec& geom, CacheDtype main,
                                          CacheDtype indexerKvDtype, std::uint64_t& outKBytes,
                                          std::uint64_t& outScaleBytes)
{
    // vLLM-Ascend chooses indexer quantization independently of the main KV format.
    if (indexerKvDtype == CacheDtype::UNSPECIFIED && main != CacheDtype::BF16 &&
        main != CacheDtype::FP16) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "Set model.indexer_kv_dtype to the effective indexer dtype for quantized GLM KV");
    }
    const auto dtype = indexerKvDtype == CacheDtype::UNSPECIFIED ? main : indexerKvDtype;
    if (dtype == CacheDtype::INT8) {
        outKBytes = static_cast<std::uint64_t>(geom.indexHeadDim);  // INT8 (1 B)
        outScaleBytes = 2ULL;                                       // FP16 scale (2 B)
        return Status::OK();
    }
    if (dtype == CacheDtype::FP8) {
        // A5 LI C8 (worker/v2/attn_utils.py): float8_e4m3fn K (1 B) + float32 scale (4 B).
        outKBytes = static_cast<std::uint64_t>(geom.indexHeadDim);
        outScaleBytes = 4ULL;
        return Status::OK();
    }
    if (dtype == CacheDtype::MXFP4) {
        // LI C4: packed 4-bit K (index_head_dim / 2) + UE8M0 scale (index_head_dim / 32).
        outKBytes = static_cast<std::uint64_t>(geom.indexHeadDim / 2U);
        outScaleBytes = static_cast<std::uint64_t>(geom.indexHeadDim / 32U);
        return Status::OK();
    }
    if (dtype == CacheDtype::BF16 || dtype == CacheDtype::FP16) {
        outKBytes = static_cast<std::uint64_t>(geom.indexHeadDim) * 2ULL;
        outScaleBytes = 0ULL;
        return Status::OK();
    }
    return Status::Error(StatusCode::UNSUPPORTED,
                         "unsupported vllm_ascend DSA model.indexer_kv_dtype (expected bf16, fp16, "
                         "int8, fp8 or mxfp4/c4)");
}

Status ComputeSglangDsaMainKvBytesPerToken(const DsaGeometrySpec& geom, CacheDtype dtype,
                                           SglangAttentionBackend backend, std::uint64_t& outBytes)
{
    // The tag's calculate_mla_kv_cache_dim uses raw FP8 for TRTLLM and when
    // both CUDA consumers use TileLang. The other supported CUDA paths use
    // the scaled cache. "flashmla" is the existing KVClient layout alias.
    const bool rawFp8 =
        backend == SglangAttentionBackend::TRTLLM || backend == SglangAttentionBackend::TILELANG;
    if (dtype == CacheDtype::FP8_E4M3 || dtype == CacheDtype::FP8) {
        if (rawFp8) {
            outBytes = static_cast<std::uint64_t>(geom.kvLoraRank) + geom.qkRopeHeadDim;
            return Status::OK();
        }
        const std::uint64_t scaleGroups = geom.kvLoraRank / 128;
        outBytes = static_cast<std::uint64_t>(geom.kvLoraRank) +
                   static_cast<std::uint64_t>(geom.qkRopeHeadDim) * 2ULL + scaleGroups * 4ULL;
        return Status::OK();
    }
    if (dtype == CacheDtype::BF16 || dtype == CacheDtype::FP16) {
        outBytes = (static_cast<std::uint64_t>(geom.kvLoraRank) + geom.qkRopeHeadDim) * 2ULL;
        return Status::OK();
    }
    return Status::Error(
        StatusCode::UNSUPPORTED,
        "unsupported sglang DSA main or draft cache dtype (expected bf16, fp16, fp8 or fp8_e4m3)");
}

Status ComputeSglangDsaIndexerBytesPerToken(const DsaGeometrySpec& geom, CacheDtype indexerKvDtype,
                                            std::uint64_t& outBytes)
{
    const auto dtype =
        indexerKvDtype == CacheDtype::UNSPECIFIED ? CacheDtype::FP8_E4M3 : indexerKvDtype;
    if (dtype == CacheDtype::FP8_E4M3 || dtype == CacheDtype::FP8) {
        // sglang v0.5.23 index_key_cache.py::IndexKeyCache._buffer_shape:
        // FP8 E4M3 K (1 B) + FP32 scale per 128 dims (4 B) -> 132 B/token for dim=128.
        const std::uint64_t scaleGroups = geom.indexHeadDim / 128;
        outBytes = static_cast<std::uint64_t>(geom.indexHeadDim) + scaleGroups * 4ULL;
        return Status::OK();
    }
    return Status::Error(StatusCode::UNSUPPORTED,
                         "unsupported sglang DSA model.indexer_kv_dtype"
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
    const bool isA5 = cfg.vllm.deviceType == AscendDeviceType::A5;
    if (cfg.blockSize % kVllmKernelBlockSize != 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "vllm_ascend DSA requires model.block_size as positive multiple of "
                             "128");
    }
    if (cfg.kvCacheDtype == CacheDtype::TURBOQUANT_4BIT_NC && isA5) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "turboquant_4bit_nc requires Ascend A2 or A3");
    }
    if ((cfg.kvCacheDtype == CacheDtype::FP8 || cfg.indexerKvDtype == CacheDtype::FP8) && !isA5) {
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

    const auto ranges = SplitLayersByPp(spec.numHiddenLayers, cfg.ppLayerCounts);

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
            plan.namespaceName = FormatNamespaceName(cfg.baseKvns, "", ppRank);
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
    // sglang v0.5.23 memory_pool.py:5371 enforces 64-token physical pages for CUDA DSA
    // (index_kpool=1, no DCP).
    if (cfg.blockSize != kSglangCudaDsaPageSize) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "sglang CUDA DSA direct_linker requires model.block_size=64");
    }

    std::uint64_t mainPerTok = 0;
    auto status = ComputeSglangDsaMainKvBytesPerToken(geom, cfg.kvCacheDtype,
                                                      cfg.sglang.attentionBackend, mainPerTok);
    if (!status.ok()) { return status; }

    std::uint64_t draftMainPerTok = mainPerTok;
    if (cfg.sglang.draftKvDtype != CacheDtype::UNSPECIFIED) {
        status = ComputeSglangDsaMainKvBytesPerToken(geom, cfg.sglang.draftKvDtype,
                                                     cfg.sglang.attentionBackend, draftMainPerTok);
        if (!status.ok()) { return status; }
    }

    std::uint64_t idxPerTok = 0;
    status = ComputeSglangDsaIndexerBytesPerToken(geom, cfg.indexerKvDtype, idxPerTok);
    if (!status.ok()) { return status; }

    const auto ranges = SplitLayersByPp(spec.numHiddenLayers, cfg.ppLayerCounts);

    const std::uint64_t mainSliceBytes = mainPerTok * cfg.blockSize;
    const std::uint64_t draftMainSliceBytes = draftMainPerTok * cfg.blockSize;
    const std::uint64_t idxSliceBytes = idxPerTok * cfg.blockSize;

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

Status AppendVllmDsv4SwaLayout(const ModelGeometrySpec& spec, const Dsv4GeometrySpec& geom,
                               const KvModelConfig& cfg, std::uint32_t firstGroup,
                               std::vector<NamespaceSlicePlan>& plans)
{
    const auto slots = geom.kvSources.size();
    if (slots == 0 || spec.numHiddenLayers % slots != 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid SWA group size");
    }
    const std::uint64_t dim = geom.headDim;
    const auto bytesPerToken =
        cfg.vllm.deviceType == AscendDeviceType::A5 ? dim + (dim / 32) * 2 : dim * 2;
    const auto sliceBytes = bytesPerToken * cfg.blockSize;
    const auto layers = spec.numHiddenLayers + cfg.mtpLayers;

    // AscendStore submits each group separately, with offsets starting at zero.
    NamespaceSlicePlan swa;
    swa.namespaceName = FormatNamespaceName(cfg.baseKvns, "swa", 0);
    swa.sliceLengths.assign(layers, sliceBytes);
    auto appendGroup = [&](std::size_t firstLayer, std::size_t count) {
        const auto group = firstGroup + swa.sources.size();
        swa.sources.push_back(
            {FormatNamespaceName(cfg.baseKvns, "group" + std::to_string(group), 0),
             firstLayer * sliceBytes, count * sliceBytes});
    };
    for (std::size_t i = 0; i < spec.numHiddenLayers; i += slots) { appendGroup(i, slots); }
    if (cfg.mtpLayers > 0) { appendGroup(spec.numHiddenLayers, cfg.mtpLayers); }
    plans.emplace_back(std::move(swa));
    return Status::OK();
}

// DeepSeek-V4.1-Flash vLLM-Ascend v0.30.0 multi-group bulk layout (PP=1).
// Mirrors vllm_ascend@v0.30.0 models/deepseek_v41/cache_config.py and pool_worker.py.
Status ExpandVllmDsv4(const ModelGeometrySpec& spec, const Dsv4GeometrySpec& geom,
                      const KvModelConfig& cfg, std::vector<NamespaceSlicePlan>& outPlans)
{
    const std::uint32_t headDim = geom.headDim;
    const bool isA5 = cfg.vllm.deviceType == AscendDeviceType::A5;
    const std::uint32_t requiredAlign = isA5 ? kDsv4A5IndexFoldRows : 2U;
    if (cfg.blockSize % requiredAlign != 0) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            std::string("vllm_ascend deepseek-v4.1-flash requires model.block_size as positive "
                        "multiple of ") +
                std::to_string(requiredAlign));
    }

    // Per-row / per-token byte sizes matching vllm_ascend/models/deepseek_v41/cache_config.py.
    const std::uint64_t mlaPerRowBytes = isA5 ? (static_cast<std::uint64_t>(headDim / 2U) +
                                                 static_cast<std::uint64_t>(headDim / 16U) * 2ULL)
                                              : (static_cast<std::uint64_t>(headDim) * 2ULL);
    const std::uint64_t idxKPerRowBytes = isA5 ? static_cast<std::uint64_t>(geom.indexHeadDim / 2U)
                                               : static_cast<std::uint64_t>(geom.indexHeadDim);
    const std::uint64_t idxScalePerRowBytes =
        isA5 ? static_cast<std::uint64_t>(geom.indexHeadDim / 32U) : 2ULL;
    const std::uint64_t idxFoldedSliceBytes =
        static_cast<std::uint64_t>(cfg.blockSize / kDsv4A5IndexFoldRows) * kDsv4A5IndexFoldRowBytes;

    std::vector<Dsv4KvSourceSpec> sortedSources = geom.kvSources;
    std::sort(
        sortedSources.begin(), sortedSources.end(),
        [](const Dsv4KvSourceSpec& a, const Dsv4KvSourceSpec& b) { return a.layerId < b.layerId; });

    // group0: Full-context MLA + Indexer owned ONLY by kvSources.
    // pool_worker.py:613 sorts layer names lexicographically inside each physical layer:
    //   ".indexer.k_cache" < ".indexer.k_cache_folded" (A5 L20) < ".long_kv_cache".
    bool hasState = false;
    NamespaceSlicePlan mlaGroup;
    mlaGroup.namespaceName = FormatNamespaceName(cfg.baseKvns, "group0", 0);
    for (const auto& src : sortedSources) {
        if (cfg.blockSize % src.compressRatio != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "model.block_size must be divisible by compress_ratio " +
                                     std::to_string(src.compressRatio));
        }
        if (src.compressRatio > 1U) { hasState = true; }
        const std::uint64_t compressedRows =
            static_cast<std::uint64_t>(cfg.blockSize / src.compressRatio);
        mlaGroup.sliceLengths.push_back(idxKPerRowBytes * compressedRows);
        mlaGroup.sliceLengths.push_back(idxScalePerRowBytes * compressedRows);
        if (isA5 && src.hasFoldedCandidate) {
            mlaGroup.sliceLengths.push_back(idxFoldedSliceBytes);
        }
        mlaGroup.sliceLengths.push_back(mlaPerRowBytes * compressedRows);
    }
    outPlans.emplace_back(std::move(mlaGroup));

    if (cfg.vllm.swaBoundedReplay) { return Status::OK(); }
    // Non-cacheable compressor state still occupies group 1 when present.
    return AppendVllmDsv4SwaLayout(spec, geom, cfg, hasState ? 2U : 1U, outPlans);
}

std::uint64_t ComputeSglangDsv4PageBytes(const SglangModelOptions& options, std::uint64_t slots,
                                         bool isCompressed)
{
    const auto layout = options.kvLayout;
    const auto backend = options.attentionBackend;
    // Matches sglang@v0.5.23 kernels/ops/attention/dsv4/kv_layout.py::KVLayout.page_bytes
    // and deepseek_v4_memory_pool.py (L174-235, L993-998, L1030-1037, L1229-1232, L2030):
    // - trtllm backend uses DeepSeekV4UniformFP8KVPool (512 B/tok) exclusively and rejects all
    //   packed V4 / V4.1 layouts.
    // - flashmla / flashmla_mega use packed V4 / V4.1 layouts and reject
    //   uniform_fp8; main SWA cache (isCompressed=false) is NEVER FP4 (always 528 B/tok for V4.1).
    if (backend == SglangAttentionBackend::TRTLLM) { return AlignUp(slots * 512ULL, 512U); }
    if (layout == SglangKvLayout::V4) { return AlignUp(slots * 584ULL, 576U); }
    const bool interleaved = layout == SglangKvLayout::V41_NEW ||
                             layout == SglangKvLayout::V41_FP4_NEW ||
                             layout == SglangKvLayout::V41_FP8_NEW;
    if (isCompressed && layout != SglangKvLayout::V41_FP8 &&
        layout != SglangKvLayout::V41_FP8_NEW) {
        return AlignUp(slots * 288ULL, interleaved ? 288U : 256U);
    }
    return AlignUp(slots * 528ULL, interleaved ? 528U : 512U);
}

// DeepSeek-V4.1-Flash SGLang Direct Linker multi-pool layout.
// Mirrors sglang/srt/mem_cache/deepseek_v4_memory_pool.py, linker_pool_assembler.py, and
// hybrid_pool_assembler.py (_dsv4_low_ratio_regions).
Status ExpandSglangDsv4(const ModelGeometrySpec& spec, const Dsv4GeometrySpec& geom,
                        const KvModelConfig& cfg, std::vector<NamespaceSlicePlan>& outPlans)
{
    const auto dtype = cfg.kvCacheDtype;
    if (dtype != CacheDtype::FP8 && dtype != CacheDtype::FP8_E4M3) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "SGLang DeepSeek-V4.1-Flash requires model.kv_cache_dtype=fp8 or fp8_e4m3");
    }
    // sglang v0.5.23 kv_cache_configurator.py:2069-2070 enforces page_size=256 on CUDA paged SWA.
    if (cfg.blockSize != kSglangCudaDsv4PageSize) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "sglang CUDA deepseek-v4.1-flash paged SWA requires model.block_size=256");
    }
    if (cfg.indexerKvDtype != CacheDtype::UNSPECIFIED && cfg.indexerKvDtype != CacheDtype::FP4) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "sglang v0.5.23 deepseek-v4.1-flash low-ratio indexers only support fp4 "
            "(68 B/slot) for model.indexer_kv_dtype");
    }
    // Group kvSources by distinct compressRatio in ascending order
    // (collect_sources_by_ratio: ratio 1 -> [20] (1 layer), ratio 2 -> [2, 8, 14] (3 layers)).
    std::vector<std::uint32_t> uniqueRatios;
    for (const auto& src : geom.kvSources) {
        if (std::find(uniqueRatios.begin(), uniqueRatios.end(), src.compressRatio) ==
            uniqueRatios.end()) {
            uniqueRatios.push_back(src.compressRatio);
        }
    }
    std::sort(uniqueRatios.begin(), uniqueRatios.end());

    // SGLang forces FP4 (68 B/compressed_slot for dim=128) for ratio 1/2 indexers.
    const std::uint64_t fp4IdxPerSlot = static_cast<std::uint64_t>(geom.indexHeadDim / 2U) +
                                        static_cast<std::uint64_t>(geom.indexHeadDim / 32U);

    constexpr std::uint32_t kPpRank = 0U;
    for (const std::uint32_t ratio : uniqueRatios) {
        if (cfg.blockSize % ratio != 0) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "model.block_size must be divisible by compress_ratio " + std::to_string(ratio));
        }
        std::uint32_t sourceCount = 0;
        for (const auto& src : geom.kvSources) {
            if (src.compressRatio == ratio) { ++sourceCount; }
        }

        const std::uint64_t compressedSlots = static_cast<std::uint64_t>(cfg.blockSize / ratio);
        const auto kvSliceBytes =
            ComputeSglangDsv4PageBytes(cfg.sglang, compressedSlots, /*isCompressed=*/true);

        const std::string poolPrefix = "deepseek_v4_c" + std::to_string(ratio);
        NamespaceSlicePlan kvPlan;
        kvPlan.namespaceName = FormatNamespaceName(cfg.baseKvns, poolPrefix, kPpRank);
        kvPlan.sliceLengths.assign(sourceCount, kvSliceBytes);
        outPlans.emplace_back(std::move(kvPlan));

        NamespaceSlicePlan idxPlan;
        idxPlan.namespaceName = FormatNamespaceName(cfg.baseKvns, poolPrefix + "_indexer", kPpRank);
        idxPlan.sliceLengths.assign(sourceCount, compressedSlots * fp4IdxPerSlot);
        outPlans.emplace_back(std::move(idxPlan));
    }

    // SWA pool: ALL num_hidden_layers target layers (40) + optional packed DSpark draft layers (3).
    // Omitted completely when --enable-encoder-swa-bounded-replay
    // (model.sglang.enable_encoder_swa_bounded_replay=true).
    if (!cfg.sglang.enableEncoderSwaBoundedReplay) {
        const auto swaSliceBytes =
            ComputeSglangDsv4PageBytes(cfg.sglang, cfg.blockSize, /*isCompressed=*/false);

        NamespaceSlicePlan swaPlan;
        swaPlan.namespaceName = FormatNamespaceName(cfg.baseKvns, "swa", kPpRank);
        swaPlan.sliceLengths.assign(spec.numHiddenLayers + cfg.mtpLayers, swaSliceBytes);
        outPlans.emplace_back(std::move(swaPlan));
    }
    return Status::OK();
}

// GLM-5.3-Flash (glm5_next) vLLM-Ascend v0.30.0 hybrid KDA (Mamba) + NoPE DSA KPool bulk layout.
// Mirrors vllm_ascend@v0.30.0 models/glm5next/{cache_config.py,attention.py,kda.py,kv_cache.py},
// patch/platform/patch_mamba_config.py, worker/model_runner_v1.py, and pool_worker.py.
Status ExpandVllmHybridKdaDsa(const ModelGeometrySpec& spec, const HybridKdaDsaGeometrySpec& geom,
                              const KvModelConfig& cfg, std::vector<NamespaceSlicePlan>& outPlans)
{
    if (geom.linearNumHeads % cfg.tpSize != 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.tp_size must be a positive divisor of linear_num_heads (" +
                                 std::to_string(geom.linearNumHeads) + "), got " +
                                 std::to_string(cfg.tpSize));
    }

    // Glm5NextIndexerCache always stores BF16 compressed K vectors without quantization scales
    // (vllm_ascend/models/glm5next/attention.py:101-108).
    if (cfg.indexerKvDtype != CacheDtype::UNSPECIFIED && cfg.indexerKvDtype != CacheDtype::BF16) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "vllm_ascend hybrid_kda_dsa requires model.indexer_kv_dtype=bf16/bfloat16");
    }

    // Main NoPE MLA (qk_rope_head_dim=0) per-token bytes (model_runner_v1.py:6371-6388,
    // ascend_config.py:928, patch_mamba_config.py:34, platform.py:511-512):
    // - empty RoPE view is dropped by pool_worker.py::_as_cache_tuple, leaving 1 tensor per layer.
    // - ONLY "int8"/"c8" (A2/A3/A5) and "fp8" (requires FP8_ATTENTION, i.e. device_type=a5)
    //   use C8-packed 528 B/tok. "fp8_e4m3" is NOT a C8 alias in vllm-ascend v0.30.0, and
    //   turboquant_4bit_nc is rejected for glm5_next by turboquant/config.py::validate_turboquant.
    const auto dtype = cfg.kvCacheDtype;
    std::uint64_t mainPerTok = 0;
    bool isC8Packed = false;
    if (dtype == CacheDtype::BF16 || dtype == CacheDtype::FP16) {
        mainPerTok = static_cast<std::uint64_t>(geom.dsa.kvLoraRank) * 2ULL;
    } else if (dtype == CacheDtype::C8 || dtype == CacheDtype::INT8 || dtype == CacheDtype::FP8) {
        if (dtype == CacheDtype::FP8 && cfg.vllm.deviceType != AscendDeviceType::A5) {
            return Status::Error(
                StatusCode::UNSUPPORTED,
                "vllm_ascend v0.30.0 hybrid_kda_dsa model.kv_cache_dtype=fp8 requires "
                "HardwareCapability.FP8_ATTENTION (set model.vllm.device_type=a5, or use "
                "model.kv_cache_dtype=int8/c8 on A2/A3)");
        }
        // get_sfa_qsfa_packed_head_dim(kv_lora_rank, 0) = kv_lora_rank + (kv_lora_rank/128)*4.
        mainPerTok = static_cast<std::uint64_t>(geom.dsa.kvLoraRank) +
                     static_cast<std::uint64_t>(geom.dsa.kvLoraRank / 128U) * 4ULL;
        isC8Packed = true;
    } else if (dtype == CacheDtype::FP8_E4M3) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "vllm_ascend v0.30.0 hybrid_kda_dsa does not treat fp8_e4m3 as a C8 alias "
            "(ascend_config.py enables SFA C8 only for int8/fp8); use int8/c8 on A2/A3 or "
            "fp8 with model.vllm.device_type=a5");
    } else {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "unsupported vllm_ascend hybrid_kda_dsa model.kv_cache_dtype "
                             "(expected bf16, fp16, int8, c8 or fp8)");
    }

    // KDA Mamba conv_state dtype (kda.py:117,148 + model.py:879):
    //   auto/bf16/bfloat16 -> 2 B (BF16); float32/fp32 -> 4 B (FP32).
    const std::uint64_t convElemBytes =
        cfg.vllm.mambaCacheDtype == MambaCacheDtype::FP32 ? 4ULL : 2ULL;

    // KDA Mamba state per layer per TP rank (kda.py:112-165):
    //   conv_state:      (3 * linear_num_heads * linear_head_dim / tp_size) * (K-1+num_spec) *
    //   elemB recurrent_state: (linear_num_heads / tp_size) * linear_head_dim^2 * 4B (FP32)
    const std::uint64_t localLinearHeads =
        static_cast<std::uint64_t>(geom.linearNumHeads / cfg.tpSize);
    const std::uint64_t localConvDim =
        3ULL * localLinearHeads * static_cast<std::uint64_t>(geom.linearHeadDim);
    const std::uint64_t convWidth =
        static_cast<std::uint64_t>(geom.linearConvKernelDim - 1U + cfg.vllm.numSpeculativeTokens);
    const std::uint64_t convSliceBytes = localConvDim * convWidth * convElemBytes;
    const std::uint64_t recurrentSliceBytes = localLinearHeads *
                                              static_cast<std::uint64_t>(geom.linearHeadDim) *
                                              static_cast<std::uint64_t>(geom.linearHeadDim) * 4ULL;
    const std::uint64_t mambaRawPageBytes = convSliceBytes + recurrentSliceBytes;

    // patch_mamba_config.py:121-137 aligns block_size to lcm(128, index_kpool * 16) and ensures
    // main MLA page covers mamba_raw_page_size; C8 further caps block_size to that exact cover.
    const std::uint32_t alignmentTokens = std::lcm(kVllmKernelBlockSize, geom.indexKpool * 16U);
    const std::uint64_t minTokens = (mambaRawPageBytes + mainPerTok - 1ULL) / mainPerTok;
    const std::uint64_t minAlignedBlockSize =
        ((minTokens + alignmentTokens - 1ULL) / alignmentTokens) * alignmentTokens;

    if (cfg.blockSize % alignmentTokens != 0) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "vllm_ascend hybrid_kda_dsa requires model.block_size as positive multiple of " +
                std::to_string(alignmentTokens) + " (effective minimum for tp_size=" +
                std::to_string(cfg.tpSize) + " is " + std::to_string(minAlignedBlockSize) + ")");
    }
    if (isC8Packed && static_cast<std::uint64_t>(cfg.blockSize) != minAlignedBlockSize) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "vllm_ascend v0.30.0 hybrid_kda_dsa C8 sets effective model.block_size=" +
                std::to_string(minAlignedBlockSize) + " for tp_size=" + std::to_string(cfg.tpSize) +
                ", got " + std::to_string(cfg.blockSize));
    }
    if (!isC8Packed && cfg.blockSize < minAlignedBlockSize) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "vllm_ascend v0.30.0 hybrid_kda_dsa requires model.block_size >= " +
                                 std::to_string(minAlignedBlockSize) +
                                 " for tp_size=" + std::to_string(cfg.tpSize) + ", got " +
                                 std::to_string(cfg.blockSize));
    }

    const std::uint64_t mainSliceBytes = mainPerTok * static_cast<std::uint64_t>(cfg.blockSize);
    const std::uint64_t idxSliceBytes =
        static_cast<std::uint64_t>(cfg.blockSize / geom.indexKpool) *
        static_cast<std::uint64_t>(geom.dsa.indexHeadDim) * 2ULL;

    constexpr std::uint32_t kPpRank = 0U;
    auto formatGroupNs = [&](std::uint32_t groupId) {
        return FormatNamespaceName(cfg.baseKvns, "group" + std::to_string(groupId), kPpRank);
    };

    // group0: Full-history NoPE MLA + BF16 compressed KPool Indexer across all DSA layers + MTP.
    // Verified lexicographical order inside each layer (pool_worker.py:1123):
    //   ".self_attn.attn" < ".self_attn.indexer.k_cache".
    const std::size_t totalDsaLayers = geom.fullAttnLayerIds.size() + cfg.mtpLayers;
    NamespaceSlicePlan dsaGroup;
    dsaGroup.namespaceName = formatGroupNs(0U);
    for (std::size_t i = 0; i < totalDsaLayers; ++i) {
        dsaGroup.sliceLengths.push_back(mainSliceBytes);
        dsaGroup.sliceLengths.push_back(idxSliceBytes);
    }
    outPlans.emplace_back(std::move(dsaGroup));

    // group1 (AscendIndexerKPoolTailSpec) has prefix_cacheable=False in vLLM-Ascend and is never
    // stored/loaded in Mooncake, while still occupying group_id=1.

    // Mamba KDA groups (group2..): linear layers are the complement of fullAttnLayerIds.
    // Recover max consecutive linear run length and round-robin partition across groups.
    // For GLM-5.3-Flash (34 KDA layers, max_run_length=3): group2=12L, group3=11L, group4=11L.
    const std::unordered_set<std::uint32_t> fullAttnSet(geom.fullAttnLayerIds.begin(),
                                                        geom.fullAttnLayerIds.end());
    std::vector<std::uint32_t> sortedLinear;
    sortedLinear.reserve(spec.numHiddenLayers);
    for (std::uint32_t layer = 0; layer < spec.numHiddenLayers; ++layer) {
        if (fullAttnSet.find(layer) == fullAttnSet.end()) { sortedLinear.push_back(layer); }
    }
    std::uint32_t maxRunLength = 1U;
    std::uint32_t currentRun = 1U;
    for (std::size_t i = 1; i < sortedLinear.size(); ++i) {
        if (sortedLinear[i] == sortedLinear[i - 1] + 1U) {
            ++currentRun;
            if (currentRun > maxRunLength) { maxRunLength = currentRun; }
        } else {
            currentRun = 1U;
        }
    }

    for (std::uint32_t offset = 0; offset < maxRunLength; ++offset) {
        const std::size_t groupLayers = (sortedLinear.size() - 1U - offset) / maxRunLength + 1U;
        NamespaceSlicePlan mambaGroup;
        mambaGroup.namespaceName = formatGroupNs(2U + offset);
        mambaGroup.sliceLengths.reserve(groupLayers * 2U);
        for (std::size_t i = 0; i < groupLayers; ++i) {
            mambaGroup.sliceLengths.push_back(convSliceBytes);
            mambaGroup.sliceLengths.push_back(recurrentSliceBytes);
        }
        outPlans.emplace_back(std::move(mambaGroup));
    }

    return Status::OK();
}

Status ExpandVllmLayout(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                        std::vector<NamespaceSlicePlan>& plans)
{
    if (const auto* dsa = std::get_if<DsaGeometrySpec>(&spec.geometry)) {
        return ExpandVllmDsa(spec, *dsa, cfg, plans);
    }
    if (const auto* dsv4 = std::get_if<Dsv4GeometrySpec>(&spec.geometry)) {
        return ExpandVllmDsv4(spec, *dsv4, cfg, plans);
    }
    return ExpandVllmHybridKdaDsa(spec, std::get<HybridKdaDsaGeometrySpec>(spec.geometry), cfg,
                                  plans);
}

Status ExpandSglangLayout(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                          std::vector<NamespaceSlicePlan>& plans)
{
    Status status;
    if (const auto* dsa = std::get_if<DsaGeometrySpec>(&spec.geometry)) {
        status = ExpandSglangDsa(spec, *dsa, cfg, plans);
    } else {
        status = ExpandSglangDsv4(spec, std::get<Dsv4GeometrySpec>(spec.geometry), cfg, plans);
    }
    if (!status.ok()) { return status; }
    // One warmup object in the base namespace is shared across PP ranks.
    plans.push_back({cfg.baseKvns, {kSglangWarmupObjectBytes}});
    return Status::OK();
}

}  // namespace

Status ComputeModelLayout(InferenceEngine engine, const KvModelConfig& modelConfig,
                          std::vector<NamespaceSlicePlan>& plans)
{
    plans.clear();
    const ModelGeometrySpec* spec = nullptr;
    auto status = ResolveModelSpec(engine, modelConfig, spec);
    if (!status.ok()) { return status; }
    return engine == InferenceEngine::VLLM_ASCEND ? ExpandVllmLayout(*spec, modelConfig, plans)
                                                  : ExpandSglangLayout(*spec, modelConfig, plans);
}

Status ComputeNamespaceSize(const NamespaceSlicePlan& plan, std::uint32_t alignment,
                            std::size_t& valueSize, std::vector<std::uint32_t>* sliceOffsets)
{
    if (plan.namespaceName.empty() || plan.sliceLengths.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "namespace name and slice list must be non-empty");
    }
    if (sliceOffsets != nullptr) {
        sliceOffsets->clear();
        sliceOffsets->reserve(plan.sliceLengths.size());
    }
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < plan.sliceLengths.size(); ++i) {
        const auto length = plan.sliceLengths[i];
        if (length == 0 || length > kMaxProtocolSliceLength) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "slice length out of 24-bit protocol limit (1..0xFFFFFF) in '" +
                                     plan.namespaceName + "'");
        }
        if (sliceOffsets != nullptr) {
            sliceOffsets->push_back(static_cast<std::uint32_t>(offset));
        }
        offset += i + 1 == plan.sliceLengths.size() ? length : AlignUp(length, alignment);
        if (offset > kMaxProtocolOffset) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "total value_size exceeds protocol uint32 limit in '" + plan.namespaceName + "'");
        }
    }
    valueSize = static_cast<std::size_t>(offset);
    return Status::OK();
}

}  // namespace kv
