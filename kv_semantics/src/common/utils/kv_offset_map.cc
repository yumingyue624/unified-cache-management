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
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include "model_spec_loader.h"
#define XXH_INLINE_ALL
#include "xxhash.h"

namespace kv {
namespace {

constexpr std::uint32_t kNamespaceHashSeed = 5381U;
constexpr std::uint32_t kVllmKernelBlockSize = 128;
constexpr std::uint32_t kSglangCudaDsaPageSize = 64;
constexpr std::uint32_t kSglangCudaDsv4PageSize = 256;
constexpr std::uint32_t kDsv4A5IndexFoldRows = 8;
constexpr std::uint64_t kDsv4A5IndexFoldRowBytes = 544;  // 8 * (64 + 4) packed uint8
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

std::string Trim(std::string_view text)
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

std::string ToLower(std::string_view text)
{
    std::string out(text);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return out;
}

bool ParseUint64(std::string_view text, std::uint64_t& value)
{
    const std::string trimmed = Trim(text);
    if (trimmed.empty()) { return false; }
    const auto* end = trimmed.data() + trimmed.size();
    const auto [rest, err] = std::from_chars(trimmed.data(), end, value);
    return err == std::errc{} && rest == end;
}

bool ParseUint32(std::string_view text, std::uint32_t& value)
{
    std::uint64_t parsed = 0;
    if (!ParseUint64(text, parsed) || parsed > std::numeric_limits<std::uint32_t>::max()) {
        return false;
    }
    value = static_cast<std::uint32_t>(parsed);
    return true;
}

bool ParseBool(std::string_view text, bool& value)
{
    const std::string lower = ToLower(Trim(text));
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

Status SafeMulAlignUp64(std::uint64_t count, std::uint64_t unitBytes, std::uint32_t alignment,
                        std::uint64_t& out)
{
    if (unitBytes > 0 && count > std::numeric_limits<std::uint64_t>::max() / unitBytes) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "uint64 slice size overflow");
    }
    return AlignUp64(count * unitBytes, alignment, out);
}

struct LayerRange {
    std::uint32_t start{0};
    std::uint32_t end{0};  // exclusive
};

Status SplitLayersByPp(std::uint32_t totalLayers, std::uint32_t ppSize,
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

Status ComputeVllmDsaMainKvLayout(const DsaGeometrySpec& geom, const std::string& kvDtype,
                                  VllmDsaMainKvLayout& outLayout)
{
    if (geom.kvLoraRank == 0 || geom.qkRopeHeadDim == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "DSA model spec requires kv_lora_rank and qk_rope_head_dim");
    }
    outLayout.bytesPerTokenSlices.clear();
    const std::string dtype = ToLower(kvDtype);
    if (dtype == "c8" || dtype == "int8" || dtype == "fp8_e4m3" || dtype == "fp8") {
        if (geom.kvLoraRank % 128 != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "kv_lora_rank must be divisible by 128 for scaled 8-bit KV");
        }
        const std::uint64_t scaleGroups = geom.kvLoraRank / 128;
        // Single fused tensor: NoPE (1 B) + RoPE (BF16, 2 B) + per-128-dim FP32 scale (4 B).
        outLayout.bytesPerTokenSlices.push_back(
            static_cast<std::uint64_t>(geom.kvLoraRank) +
            static_cast<std::uint64_t>(geom.qkRopeHeadDim) * 2ULL + scaleGroups * 4ULL);
        return Status::OK();
    }
    if (dtype == "turboquant_4bit_nc") {
        if (geom.kvLoraRank % 2 != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "kv_lora_rank must be even for turboquant_4bit_nc");
        }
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
        outLayout.bytesPerTokenSlices.push_back(
            static_cast<std::uint64_t>(geom.qkRopeHeadDim) * 2ULL);
        return Status::OK();
    }
    return Status::Error(StatusCode::UNSUPPORTED,
                         "unsupported vllm_ascend DSA model.kv_dtype: " + kvDtype);
}

Status ComputeVllmDsaIndexerBytesPerToken(const DsaGeometrySpec& geom, const std::string& kvDtype,
                                          const std::string& indexerDtype,
                                          std::uint64_t& outKBytes,
                                          std::uint64_t& outScaleBytes)
{
    if (geom.indexHeadDim == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "DSA model spec requires index_head_dim > 0");
    }
    // When model.indexer_dtype is omitted, follow unquantized BF16/FP16 main KV (matching
    // vllm-ascend v0.30.0 default BF16 indexer on unquantized GLM-5.2/5.3) and default to int8
    // for quantized main KV (c8/int8/fp8/turboquant_4bit_nc).
    const std::string normalizedKv = ToLower(kvDtype);
    const bool unquantizedMain = (normalizedKv == "bf16" || normalizedKv == "bfloat16" ||
                                  normalizedKv == "fp16" || normalizedKv == "float16");
    const std::string dtype =
        indexerDtype.empty() ? (unquantizedMain ? normalizedKv : "int8")
                             : ToLower(indexerDtype);
    if (dtype == "int8") {
        outKBytes = static_cast<std::uint64_t>(geom.indexHeadDim);  // INT8 (1 B)
        outScaleBytes = 2ULL;                                       // FP16 scale (2 B)
        return Status::OK();
    }
    if (dtype == "fp8" || dtype == "fp8_e4m3") {
        // A5 LI C8 (worker/v2/attn_utils.py): float8_e4m3fn K (1 B) + float32 scale (4 B).
        outKBytes = static_cast<std::uint64_t>(geom.indexHeadDim);
        outScaleBytes = 4ULL;
        return Status::OK();
    }
    if (dtype == "mxfp4" || dtype == "c4") {
        if (geom.indexHeadDim % 32 != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "index_head_dim must be divisible by 32 for mxfp4 indexer");
        }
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
                         "unsupported vllm_ascend DSA model.indexer_dtype: " + indexerDtype);
}

Status ComputeSglangDsaMainKvBytesPerToken(const DsaGeometrySpec& geom,
                                           const std::string& kvDtype,
                                           const std::string& attnBackend,
                                           std::uint64_t& outBytes)
{
    if (geom.kvLoraRank == 0 || geom.qkRopeHeadDim == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "DSA model spec requires kv_lora_rank and qk_rope_head_dim");
    }
    const std::string dtype = ToLower(kvDtype);
    const std::string backend = ToLower(attnBackend);
    // The tag's calculate_mla_kv_cache_dim uses raw FP8 for TRTLLM and when
    // both CUDA consumers use TileLang. The other supported CUDA paths use
    // the scaled cache. "flashmla" is the existing KVClient layout alias.
    const bool rawFp8 = backend == "trtllm" || backend == "tilelang";
    if (!rawFp8 && !backend.empty() && backend != "flashmla" && backend != "flashmla_kv" &&
        backend != "flashmla_auto" && backend != "flashmla_sparse" &&
        backend != "flashmla_sparse_q8" && backend != "flashinfer_sparse_mla" &&
        backend != "triton_sparse_mla" && backend != "fa3") {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "unsupported CUDA SGLang DSA model.sglang.attn_backend: " + attnBackend);
    }
    if (dtype == "fp8_e4m3" || dtype == "fp8") {
        if (rawFp8) {
            outBytes = static_cast<std::uint64_t>(geom.kvLoraRank) + geom.qkRopeHeadDim;
            return Status::OK();
        }
        if (geom.kvLoraRank % 128 != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "kv_lora_rank must be divisible by 128 for scaled FP8 KV");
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
                         "unsupported sglang DSA model.kv_dtype: " + kvDtype);
}

Status ComputeSglangDsaIndexerBytesPerToken(const DsaGeometrySpec& geom,
                                            const std::string& indexerDtype,
                                            std::uint64_t& outBytes)
{
    if (geom.indexHeadDim == 0 || geom.indexHeadDim % 128 != 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "DSA model spec requires index_head_dim as positive multiple of 128");
    }
    const std::string dtype = indexerDtype.empty() ? "fp8_e4m3" : ToLower(indexerDtype);
    if (dtype == "fp8_e4m3" || dtype == "fp8") {
        // sglang v0.5.23 index_key_cache.py::IndexKeyCache._buffer_shape:
        // FP8 E4M3 K (1 B) + FP32 scale per 128 dims (4 B) -> 132 B/token for dim=128.
        const std::uint64_t scaleGroups = geom.indexHeadDim / 128;
        outBytes = static_cast<std::uint64_t>(geom.indexHeadDim) + scaleGroups * 4ULL;
        return Status::OK();
    }
    return Status::Error(StatusCode::UNSUPPORTED,
                         "unsupported sglang DSA model.indexer_dtype: " + indexerDtype +
                             " (sglang v0.5.23 IndexKeyCache only supports fp8_e4m3/fp8, "
                             "132 B/token)");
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
    if (!cfg.vllm.useLayerwise && cfg.vllm.layerwiseMaxTransferBytes > 0) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "model.vllm.layerwise_max_transfer_bytes is only supported when "
            "model.vllm.use_layerwise=true");
    }

    const auto* geom = std::get_if<DsaGeometrySpec>(&spec.geometry);
    if (geom == nullptr) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "expected DSA model geometry spec");
    }

    VllmDsaMainKvLayout mainLayout;
    auto status = ComputeVllmDsaMainKvLayout(*geom, cfg.kvDtype, mainLayout);
    if (!status.ok()) { return status; }

    std::uint64_t idxKPerTok = 0;
    std::uint64_t idxScalePerTok = 0;
    status = ComputeVllmDsaIndexerBytesPerToken(*geom, cfg.kvDtype, cfg.indexerDtype, idxKPerTok,
                                                idxScalePerTok);
    if (!status.ok()) { return status; }

    std::vector<LayerRange> ranges;
    status = SplitLayersByPp(spec.numHiddenLayers, cfg.ppSize, cfg.ppLayerCounts,
                             InferenceEngine::VLLM_ASCEND, ranges);
    if (!status.ok()) { return status; }

    const auto activeIndexerLayers = BuildActiveIndexerLayerSet(spec, engineSpec);
    const std::uint64_t idxKSliceBytes = idxKPerTok * cfg.blockSize;
    const std::uint64_t idxScaleSliceBytes = idxScalePerTok * cfg.blockSize;
    const std::uint32_t scale = cfg.blockSize / kVllmKernelBlockSize;
    const std::uint32_t mainStrideSegments = cfg.vllm.mainKvStrideSplit ? scale : 1U;
    const std::uint32_t indexerStrideSegments = cfg.vllm.indexerStrideSplit ? scale : 1U;
    const std::uint64_t maxBytes = cfg.vllm.layerwiseMaxTransferBytes;
    const bool bulkMode = !cfg.vllm.useLayerwise;

    if (cfg.vllm.bulkCoalescedMainKv) {
        if (!bulkMode) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "model.vllm.bulk_coalesced_main_kv is only supported when "
                "model.vllm.use_layerwise=false");
        }
        if (mainLayout.bytesPerTokenSlices.size() != 2U) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "model.vllm.bulk_coalesced_main_kv requires two same-dtype main KV tensors "
                "(bf16/fp16)");
        }
        if (scale <= 1U) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "model.vllm.bulk_coalesced_main_kv requires model.block_size > 128 (scale > 1)");
        }
    }

    auto appendLayerSlices = [&](bool hasIndexer, std::vector<std::uint64_t>& outSlices) {
        if (cfg.vllm.bulkCoalescedMainKv) {
            // vllm-ascend v0.30.0 pool_worker.py::_get_combined_cache_transfer_segments:
            // Coalesces adjacent same-storage NoPE + RoPE MLA views for complete bulk pages:
            // - no inter-page gap (main_kv_stride_split=false): 1 slice [first_len + second_len]
            // - inter-page gap (main_kv_stride_split=true): `scale` slices of page_bytes each.
            const std::uint64_t combinedPerTok =
                mainLayout.bytesPerTokenSlices[0] + mainLayout.bytesPerTokenSlices[1];
            AppendSegments(combinedPerTok * cfg.blockSize, mainStrideSegments, maxBytes, outSlices);
        } else {
            for (const std::uint64_t perTokBytes : mainLayout.bytesPerTokenSlices) {
                AppendSegments(perTokBytes * cfg.blockSize, mainStrideSegments, maxBytes,
                               outSlices);
            }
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
    // sglang v0.5.23 memory_pool.py:5371 enforces 64-token physical pages for CUDA DSA
    // (index_kpool=1, no DCP).
    if (cfg.blockSize != kSglangCudaDsaPageSize) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "sglang CUDA DSA direct_linker requires model.block_size=64");
    }
    if (cfg.kvDtype.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.kv_dtype is required");
    }

    const std::string draftMode = ToLower(cfg.sglang.draftMode);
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
                             "unsupported model.sglang.draft_mode for DSA direct_linker: " +
                                 cfg.sglang.draftMode);
    }

    const auto* geom = std::get_if<DsaGeometrySpec>(&spec.geometry);
    if (geom == nullptr) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "expected DSA model geometry spec");
    }

    std::uint64_t mainPerTok = 0;
    auto status =
        ComputeSglangDsaMainKvBytesPerToken(*geom, cfg.kvDtype, cfg.sglang.attnBackend, mainPerTok);
    if (!status.ok()) { return status; }

    std::uint64_t draftMainPerTok = mainPerTok;
    if (draftMode == "packed_mtp" && !cfg.sglang.draftKvDtype.empty()) {
        status = ComputeSglangDsaMainKvBytesPerToken(*geom, cfg.sglang.draftKvDtype,
                                                     cfg.sglang.attnBackend, draftMainPerTok);
        if (!status.ok()) { return status; }
    }

    std::uint64_t idxPerTok = 0;
    status = ComputeSglangDsaIndexerBytesPerToken(*geom, cfg.indexerDtype, idxPerTok);
    if (!status.ok()) { return status; }

    std::vector<LayerRange> ranges;
    status = SplitLayersByPp(spec.numHiddenLayers, cfg.ppSize, cfg.ppLayerCounts,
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

// DeepSeek-V4.1-Flash vLLM-Ascend v0.30.0 multi-group bulk layout (PP=1).
// Mirrors vllm_ascend@v0.30.0 models/deepseek_v41/cache_config.py and pool_worker.py.
Status ExpandVllmDsv4(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                      const EngineCapabilitySpec& /*engineSpec*/,
                      std::vector<NamespaceSlicePlan>& outPlans)
{
    if (cfg.baseKvns.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.base_kvns is required");
    }
    if (cfg.ppSize > 1) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "vllm_ascend v0.30.0 deepseek-v4.1-flash only supports model.pp_size=1");
    }
    const auto* geom = std::get_if<Dsv4GeometrySpec>(&spec.geometry);
    if (geom == nullptr) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "expected DSV4 model geometry spec");
    }
    if (geom->compressRatios.size() != spec.numHiddenLayers) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "deepseek-v4.1-flash model-configs.json requires compress_ratios "
                             "matching num_hidden_layers");
    }
    const std::uint32_t headDim = geom->headDim;
    if (headDim == 0 || geom->indexHeadDim == 0 || geom->kvSourceLayerIds.empty()) {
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
        cfg.vllm.hardwareProfile.empty() ? "a2_a3" : ToLower(cfg.vllm.hardwareProfile);
    if (hw != "a2_a3" && hw != "a5") {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "unsupported model.vllm.hardware_profile: " +
                                 cfg.vllm.hardwareProfile);
    }
    const bool isA5 = (hw == "a5");
    if (isA5 && (headDim % 32U != 0 || geom->indexHeadDim % 32U != 0)) {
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

    // Validate pp_layer_counts if explicitly provided even at PP=1.
    std::vector<LayerRange> ranges;
    auto status = SplitLayersByPp(spec.numHiddenLayers, cfg.ppSize, cfg.ppLayerCounts,
                                  InferenceEngine::VLLM_ASCEND, ranges);
    if (!status.ok()) { return status; }

    // Per-row / per-token byte sizes matching vllm_ascend/models/deepseek_v41/cache_config.py.
    const std::uint64_t mlaPerRowBytes =
        isA5 ? (static_cast<std::uint64_t>(headDim / 2U) +
                static_cast<std::uint64_t>(headDim / 16U) * 2ULL)
             : (static_cast<std::uint64_t>(headDim) * 2ULL);
    const std::uint64_t idxKPerRowBytes =
        isA5 ? static_cast<std::uint64_t>(geom->indexHeadDim / 2U)
             : static_cast<std::uint64_t>(geom->indexHeadDim);
    const std::uint64_t idxScalePerRowBytes =
        isA5 ? static_cast<std::uint64_t>(geom->indexHeadDim / 32U) : 2ULL;
    const std::uint64_t idxFoldedSliceBytes =
        static_cast<std::uint64_t>(cfg.blockSize / kDsv4A5IndexFoldRows) * kDsv4A5IndexFoldRowBytes;
    const std::uint64_t swaPerTokBytes =
        isA5 ? (static_cast<std::uint64_t>(headDim) +
                static_cast<std::uint64_t>(headDim / 32U) * 2ULL)
             : (static_cast<std::uint64_t>(headDim) * 2ULL);
    const std::uint64_t swaSliceBytes = swaPerTokBytes * cfg.blockSize;

    std::vector<std::uint32_t> sortedSources = geom->kvSourceLayerIds;
    std::sort(sortedSources.begin(), sortedSources.end());
    const std::size_t numSlots = sortedSources.size();
    if (spec.numHiddenLayers % numSlots != 0) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "deepseek-v4.1-flash num_hidden_layers must be divisible by len(kv_source_layer_ids)");
    }

    constexpr std::uint32_t kPpRank = 0U;
    auto formatGroupNs = [&](std::uint32_t groupId) {
        return FormatNamespaceName(cfg.baseKvns, "group" + std::to_string(groupId), kPpRank);
    };

    outPlans.clear();

    // group0: Full-context MLA + Indexer owned ONLY by kv_source_layer_ids.
    // pool_worker.py:613 sorts layer names lexicographically inside each physical layer:
    //   ".indexer.k_cache" < ".indexer.k_cache_folded" (A5 L20) < ".long_kv_cache".
    bool hasState = false;
    NamespaceSlicePlan mlaGroup;
    mlaGroup.namespaceName = formatGroupNs(0U);
    for (const std::uint32_t layer : sortedSources) {
        const std::uint32_t ratio = geom->compressRatios[layer];
        if (ratio == 0 || cfg.blockSize % ratio != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid compress_ratio for kv_source_layer_id " +
                                     std::to_string(layer));
        }
        if (ratio > 1U) { hasState = true; }
        const std::uint64_t compressedRows = static_cast<std::uint64_t>(cfg.blockSize / ratio);
        mlaGroup.sliceLengths.push_back(idxKPerRowBytes * compressedRows);
        mlaGroup.sliceLengths.push_back(idxScalePerRowBytes * compressedRows);
        if (isA5 && geom->candidateSourceLayerId.has_value() &&
            *geom->candidateSourceLayerId == layer) {
            mlaGroup.sliceLengths.push_back(idxFoldedSliceBytes);
        }
        mlaGroup.sliceLengths.push_back(mlaPerRowBytes * compressedRows);
    }
    outPlans.emplace_back(std::move(mlaGroup));

    // group1 (CircularBufferSpec compressor state) has prefix_cacheable=False in vLLM-Ascend
    // and is never stored/loaded in Mooncake, while still occupying group_id=1.
    const std::uint32_t swaGroupStart = hasState ? 2U : 1U;

    // Target SWA groups: every backbone layer owns an SWA cache, transposed across numSlots
    // physical slots (v0.30.0 cache_config.py::group_cache_specs -> group2..group11).
    const std::uint32_t numSwaGroups = static_cast<std::uint32_t>(spec.numHiddenLayers / numSlots);
    for (std::uint32_t g = 0; g < numSwaGroups; ++g) {
        NamespaceSlicePlan swaGroup;
        swaGroup.namespaceName = formatGroupNs(swaGroupStart + g);
        swaGroup.sliceLengths.assign(numSlots, swaSliceBytes);
        outPlans.emplace_back(std::move(swaGroup));
    }

    // Optional DSpark draft SWA group (group12 with 3 draft layers).
    if (cfg.vllm.mtpLayers > 0) {
        NamespaceSlicePlan draftGroup;
        draftGroup.namespaceName = formatGroupNs(swaGroupStart + numSwaGroups);
        draftGroup.sliceLengths.assign(cfg.vllm.mtpLayers, swaSliceBytes);
        outPlans.emplace_back(std::move(draftGroup));
    }
    return Status::OK();
}

Status ComputeSglangDsv4PageBytes(const std::string& kvDtype, const std::string& attnBackend,
                                  std::uint64_t slots, bool isCompressed, std::uint64_t& outBytes)
{
    const std::string dtype = ToLower(kvDtype);
    const std::string backend = attnBackend.empty() ? "flashmla" : ToLower(attnBackend);

    // Matches sglang@v0.5.23 kernels/ops/attention/dsv4/kv_layout.py::KVLayout.page_bytes
    // and deepseek_v4_memory_pool.py (L174-235, L993-998, L1030-1037, L1229-1232, L2030):
    // - trtllm backend uses DeepSeekV4UniformFP8KVPool (512 B/tok) exclusively and rejects all
    //   packed V4 / V4.1 layouts.
    // - flashmla / flashmla_mega use packed V4 / V4.1 layouts and reject
    //   uniform_fp8; main SWA cache (isCompressed=false) is NEVER FP4 (always 528 B/tok for V4.1).
    if (backend == "trtllm") {
        if (dtype == "uniform_fp8" || dtype == "fp8_e4m3" || dtype == "fp8") {
            return SafeMulAlignUp64(slots, 512ULL, 512U, outBytes);
        }
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "sglang deepseek-v4.1-flash with model.sglang.attn_backend=trtllm only supports "
            "uniform FP8 pools (uniform_fp8, fp8, fp8_e4m3), got model.kv_dtype=" +
                kvDtype);
    }

    if (backend != "flashmla" && backend != "flashmla_mega") {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "unsupported model.sglang.attn_backend for deepseek-v4.1-flash: " + attnBackend);
    }

    if (dtype == "v4") {
        if (backend == "flashmla_mega") {
            return Status::Error(
                StatusCode::UNSUPPORTED,
                "sglang deepseek-v4.1-flash with model.sglang.attn_backend=flashmla_mega "
                "uses V4.1 layouts, not v4");
        }
        return SafeMulAlignUp64(slots, 584ULL, 576U, outBytes);
    }
    if (dtype == "v41" || dtype == "v41_new" || dtype == "v41_fp4" || dtype == "v41_fp4_new") {
        const bool interleaved = (dtype == "v41_new" || dtype == "v41_fp4_new");
        if (isCompressed) {
            return SafeMulAlignUp64(slots, 288ULL, interleaved ? 288U : 256U, outBytes);
        }
        return SafeMulAlignUp64(slots, 528ULL, interleaved ? 528U : 512U, outBytes);
    }
    if (dtype == "v41_fp8" || dtype == "v41_fp8_new") {
        const bool interleaved = (dtype == "v41_fp8_new");
        return SafeMulAlignUp64(slots, 528ULL, interleaved ? 528U : 512U, outBytes);
    }
    if (dtype == "uniform_fp8") {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "sglang deepseek-v4.1-flash model.kv_dtype=uniform_fp8 requires "
            "model.sglang.attn_backend=trtllm, got " +
                backend);
    }
    if (dtype == "fp8_e4m3" || dtype == "fp8") {
        // sglang v0.5.23 select_dsv4_kv_layout() selects V4 vs V41/V41_NEW (+ auto FP4 compressed)
        // based on runtime GPU SM capability and env vars; bare fp8 cannot uniquely determine sizes.
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "ambiguous model.kv_dtype='" + kvDtype + "' with model.sglang.attn_backend=" + backend +
                " for sglang deepseek-v4.1-flash: specify explicit runtime layout "
                "(v4, v41, v41_new, v41_fp8, v41_fp8_new, v41_fp4, v41_fp4_new, "
                "or uniform_fp8 with trtllm)");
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
    if (cfg.kvDtype.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.kv_dtype is required");
    }
    // sglang v0.5.23 kv_cache_configurator.py:2069-2070 enforces page_size=256 on CUDA paged SWA.
    if (cfg.blockSize != kSglangCudaDsv4PageSize) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "sglang CUDA deepseek-v4.1-flash paged SWA requires model.block_size=256");
    }
    if (!cfg.indexerDtype.empty() && ToLower(cfg.indexerDtype) != "fp4") {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "sglang v0.5.23 deepseek-v4.1-flash low-ratio indexers only support fp4 "
            "(68 B/slot), got model.indexer_dtype=" +
                cfg.indexerDtype);
    }
    if (cfg.ppSize > 1) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "sglang deepseek-v4.1-flash does not support pp_size > 1");
    }
    const std::string draftMode = ToLower(cfg.sglang.draftMode);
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

    const auto* geom = std::get_if<Dsv4GeometrySpec>(&spec.geometry);
    if (geom == nullptr) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "expected DSV4 model geometry spec");
    }
    if (geom->headDim == 0 || geom->indexHeadDim == 0 || geom->indexHeadDim % 32 != 0 ||
        geom->compressRatios.size() != spec.numHiddenLayers || geom->kvSourceLayerIds.empty()) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "deepseek-v4.1-flash model-configs.json requires head_dim, index_head_dim, "
            "compress_ratios, and kv_source_layer_ids");
    }

    // Group kv_source_layer_ids by distinct non-zero compress_ratio in ascending order
    // (collect_sources_by_ratio: ratio 1 -> [20] (1 layer), ratio 2 -> [2, 8, 14] (3 layers)).
    std::vector<std::uint32_t> uniqueRatios;
    for (const std::uint32_t layer : geom->kvSourceLayerIds) {
        if (layer >= spec.numHiddenLayers) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "kv_source_layer_id out of range in model-configs.json");
        }
        const std::uint32_t r = geom->compressRatios[layer];
        if (r == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid compress_ratio=0 for kv_source_layer_id " +
                                     std::to_string(layer));
        }
        if (std::find(uniqueRatios.begin(), uniqueRatios.end(), r) == uniqueRatios.end()) {
            uniqueRatios.push_back(r);
        }
    }
    std::sort(uniqueRatios.begin(), uniqueRatios.end());

    // SGLang forces FP4 (68 B/compressed_slot for dim=128) for ratio 1/2 indexers.
    const std::uint64_t fp4IdxPerSlot = static_cast<std::uint64_t>(geom->indexHeadDim / 2U) +
                                        static_cast<std::uint64_t>(geom->indexHeadDim / 32U);

    outPlans.clear();
    constexpr std::uint32_t kPpRank = 0U;
    for (const std::uint32_t ratio : uniqueRatios) {
        if (cfg.blockSize % ratio != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "model.block_size must be divisible by compress_ratio " +
                                     std::to_string(ratio));
        }
        std::uint32_t sourceCount = 0;
        for (const std::uint32_t layer : geom->kvSourceLayerIds) {
            if (geom->compressRatios[layer] == ratio) { ++sourceCount; }
        }
        if (sourceCount == 0) { continue; }

        const std::uint64_t compressedSlots = static_cast<std::uint64_t>(cfg.blockSize / ratio);
        std::uint64_t kvSliceBytes = 0;
        auto status = ComputeSglangDsv4PageBytes(cfg.kvDtype, cfg.sglang.attnBackend,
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
    // Omitted completely when --enable-encoder-swa-bounded-replay (model.sglang.swa_bounded_replay=true).
    if (!cfg.sglang.swaBoundedReplay) {
        std::uint64_t swaSliceBytes = 0;
        auto status = ComputeSglangDsv4PageBytes(cfg.kvDtype, cfg.sglang.attnBackend, cfg.blockSize,
                                                 /*isCompressed=*/false, swaSliceBytes);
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

// GLM-5.3-Flash (glm5_next) vLLM-Ascend v0.30.0 hybrid KDA (Mamba) + NoPE DSA KPool bulk layout.
// Mirrors vllm_ascend@v0.30.0 models/glm5next/{cache_config.py,attention.py,kda.py,kv_cache.py},
// patch/platform/patch_mamba_config.py, worker/model_runner_v1.py, and pool_worker.py.
Status ExpandVllmHybridKdaDsa(const ModelGeometrySpec& spec, const KvModelConfig& cfg,
                              const EngineCapabilitySpec& /*engineSpec*/,
                              std::vector<NamespaceSlicePlan>& outPlans)
{
    if (cfg.baseKvns.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.base_kvns is required");
    }
    if (cfg.kvDtype.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.kv_dtype is required");
    }
    if (cfg.ppSize > 1) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "vllm_ascend v0.30.0 hybrid_kda_dsa (glm-5.3-flash) only supports model.pp_size=1");
    }
    if (cfg.vllm.layerwiseMaxTransferBytes > 0) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "model.vllm.layerwise_max_transfer_bytes is only supported when "
            "model.vllm.use_layerwise=true");
    }
    if (cfg.vllm.bulkCoalescedMainKv) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "model.vllm.bulk_coalesced_main_kv is not applicable to NoPE hybrid_kda_dsa "
            "(single main MLA tensor per layer)");
    }
    if (cfg.vllm.mtpLayers > spec.numNextnPredictLayers) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.vllm.mtp_layers exceeds model num_nextn_predict_layers");
    }
    const auto* geom = std::get_if<HybridKdaDsaGeometrySpec>(&spec.geometry);
    if (geom == nullptr) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "expected hybrid_kda_dsa model geometry spec");
    }
    if (geom->dsa.kvLoraRank == 0 || geom->dsa.qkRopeHeadDim != 0 || geom->dsa.indexHeadDim == 0 ||
        geom->indexKpool <= 1 || geom->linearNumHeads == 0 || geom->linearHeadDim == 0 ||
        geom->linearConvKernelDim < 2 || geom->fullAttnLayerIds.empty() ||
        geom->linearLayerIds.empty()) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "hybrid_kda_dsa model-configs.json requires kv_lora_rank, qk_rope_head_dim=0, "
            "index_head_dim, index_kpool>1, linear_num_heads, linear_head_dim, "
            "linear_conv_kernel_dim>=2, full_attn_layer_ids, and linear_layer_ids");
    }
    if (cfg.tpSize == 0 || geom->linearNumHeads % cfg.tpSize != 0) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "model.tp_size must be a positive divisor of linear_num_heads (" +
                std::to_string(geom->linearNumHeads) + "), got " + std::to_string(cfg.tpSize));
    }

    // Glm5NextIndexerCache always stores BF16 compressed K vectors without quantization scales
    // (vllm_ascend/models/glm5next/attention.py:101-108).
    if (!cfg.indexerDtype.empty()) {
        const std::string idxDtype = ToLower(cfg.indexerDtype);
        if (idxDtype != "bf16" && idxDtype != "bfloat16") {
            return Status::Error(
                StatusCode::UNSUPPORTED,
                "vllm_ascend v0.30.0 hybrid_kda_dsa compressed indexer cache only supports "
                "bf16/bfloat16, got model.indexer_dtype=" +
                    cfg.indexerDtype);
        }
    }

    // Main NoPE MLA (qk_rope_head_dim=0) per-token bytes (model_runner_v1.py:6371-6388,
    // ascend_config.py:928, patch_mamba_config.py:34, platform.py:511-512):
    // - empty RoPE view is dropped by pool_worker.py::_as_cache_tuple, leaving 1 tensor per layer.
    // - ONLY "int8"/"c8" (A2/A3/A5) and "fp8" (requires FP8_ATTENTION, i.e. hardware_profile=a5)
    //   use C8-packed 528 B/tok. "fp8_e4m3" is NOT a C8 alias in vllm-ascend v0.30.0, and
    //   turboquant_4bit_nc is rejected for glm5_next by turboquant/config.py::validate_turboquant.
    const std::string dtype = ToLower(cfg.kvDtype);
    const std::string hw =
        cfg.vllm.hardwareProfile.empty() ? "a2_a3" : ToLower(cfg.vllm.hardwareProfile);
    if (hw != "a2_a3" && hw != "a5") {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "unsupported model.vllm.hardware_profile for hybrid_kda_dsa: " +
                                 cfg.vllm.hardwareProfile + " (expected a2_a3 or a5)");
    }
    std::uint64_t mainPerTok = 0;
    bool isC8Packed = false;
    if (dtype == "bf16" || dtype == "fp16" || dtype == "bfloat16" || dtype == "float16") {
        mainPerTok = static_cast<std::uint64_t>(geom->dsa.kvLoraRank) * 2ULL;
    } else if (dtype == "c8" || dtype == "int8" || dtype == "fp8") {
        if (dtype == "fp8" && hw != "a5") {
            return Status::Error(
                StatusCode::UNSUPPORTED,
                "vllm_ascend v0.30.0 hybrid_kda_dsa model.kv_dtype=fp8 requires "
                "HardwareCapability.FP8_ATTENTION (set model.vllm.hardware_profile=a5, or use "
                "model.kv_dtype=int8/c8 on A2/A3)");
        }
        if (geom->dsa.kvLoraRank % 128U != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "hybrid_kda_dsa C8 requires kv_lora_rank divisible by 128");
        }
        // get_sfa_qsfa_packed_head_dim(kv_lora_rank, 0) = kv_lora_rank + (kv_lora_rank/128)*4.
        mainPerTok = static_cast<std::uint64_t>(geom->dsa.kvLoraRank) +
                     static_cast<std::uint64_t>(geom->dsa.kvLoraRank / 128U) * 4ULL;
        isC8Packed = true;
    } else if (dtype == "fp8_e4m3") {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "vllm_ascend v0.30.0 hybrid_kda_dsa does not treat fp8_e4m3 as a C8 alias "
            "(ascend_config.py enables SFA C8 only for int8/fp8); use int8/c8 on A2/A3 or "
            "fp8 with model.vllm.hardware_profile=a5");
    } else {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "unsupported vllm_ascend hybrid_kda_dsa model.kv_dtype: " +
                                 cfg.kvDtype);
    }

    // Speculative decoding on GLM-5.3-Flash (mtp.py:112,163 + kda.py:131,150-152):
    // - Glm5NextMultiTokenPredictor reuses `mtp_layers` physical DSA layer(s) across steps
    //   (<= num_nextn_predict_layers=1), while KDA conv_state width grows with
    //   `num_speculative_tokens` (up to KDA_MAX_RECURRENT_TOKENS - 1 = 7).
    constexpr std::uint32_t kKdaMaxSpeculativeTokens = 7U;
    if (cfg.vllm.numSpeculativeTokens > 0U && cfg.vllm.mtpLayers == 0U) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "model.vllm.mtp_layers must be > 0 (e.g. 1) when "
            "model.vllm.num_speculative_tokens > 0");
    }
    if (cfg.vllm.numSpeculativeTokens > 0U && cfg.vllm.numSpeculativeTokens < cfg.vllm.mtpLayers) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "model.vllm.num_speculative_tokens cannot be smaller than model.vllm.mtp_layers");
    }
    const std::uint32_t effectiveNumSpec =
        (cfg.vllm.numSpeculativeTokens > 0U) ? cfg.vllm.numSpeculativeTokens : cfg.vllm.mtpLayers;
    if (effectiveNumSpec > kKdaMaxSpeculativeTokens) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "vllm_ascend v0.30.0 GLM KDA supports at most 7 speculative tokens, got " +
                std::to_string(effectiveNumSpec));
    }

    // KDA Mamba conv_state dtype (kda.py:117,148 + model.py:879):
    //   auto/bf16/bfloat16 -> 2 B (BF16); float32/fp32 -> 4 B (FP32).
    const std::string mambaDtype =
        cfg.vllm.mambaCacheDtype.empty() ? "auto" : ToLower(cfg.vllm.mambaCacheDtype);
    std::uint64_t convElemBytes = 0;
    if (mambaDtype == "auto" || mambaDtype == "bf16" || mambaDtype == "bfloat16") {
        convElemBytes = 2ULL;
    } else if (mambaDtype == "float32" || mambaDtype == "fp32") {
        convElemBytes = 4ULL;
    } else {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "unsupported vllm_ascend hybrid_kda_dsa model.vllm.mamba_cache_dtype: " +
                cfg.vllm.mambaCacheDtype + " (expected auto, bf16/bfloat16, or float32/fp32)");
    }

    // KDA Mamba state per layer per TP rank (kda.py:112-165):
    //   conv_state:      (3 * linear_num_heads * linear_head_dim / tp_size) * (K-1+num_spec) * elemB
    //   recurrent_state: (linear_num_heads / tp_size) * linear_head_dim^2 * 4B (FP32)
    const std::uint64_t localLinearHeads =
        static_cast<std::uint64_t>(geom->linearNumHeads / cfg.tpSize);
    const std::uint64_t localConvDim =
        3ULL * localLinearHeads * static_cast<std::uint64_t>(geom->linearHeadDim);
    const std::uint64_t convWidth =
        static_cast<std::uint64_t>(geom->linearConvKernelDim - 1U + effectiveNumSpec);
    const std::uint64_t convSliceBytes = localConvDim * convWidth * convElemBytes;
    const std::uint64_t recurrentSliceBytes = localLinearHeads *
                                              static_cast<std::uint64_t>(geom->linearHeadDim) *
                                              static_cast<std::uint64_t>(geom->linearHeadDim) *
                                              4ULL;
    const std::uint64_t mambaRawPageBytes = convSliceBytes + recurrentSliceBytes;

    // patch_mamba_config.py:121-137 aligns block_size to lcm(128, index_kpool * 16) and ensures
    // main MLA page covers mamba_raw_page_size; C8 further caps block_size to that exact cover.
    const std::uint32_t alignmentTokens = std::lcm(kVllmKernelBlockSize, geom->indexKpool * 16U);
    const std::uint64_t minTokens = (mambaRawPageBytes + mainPerTok - 1ULL) / mainPerTok;
    const std::uint64_t minAlignedBlockSize =
        ((minTokens + alignmentTokens - 1ULL) / alignmentTokens) * alignmentTokens;

    if (cfg.blockSize == 0 || cfg.blockSize % alignmentTokens != 0 ||
        cfg.blockSize % geom->indexKpool != 0) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "vllm_ascend hybrid_kda_dsa requires model.block_size as positive multiple of " +
                std::to_string(alignmentTokens) + " (effective minimum for tp_size=" +
                std::to_string(cfg.tpSize) + ", kv_dtype=" + cfg.kvDtype + " is " +
                std::to_string(minAlignedBlockSize) + ")");
    }
    if (isC8Packed && static_cast<std::uint64_t>(cfg.blockSize) != minAlignedBlockSize) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "vllm_ascend v0.30.0 hybrid_kda_dsa C8 sets effective model.block_size=" +
                std::to_string(minAlignedBlockSize) + " for tp_size=" + std::to_string(cfg.tpSize) +
                ", got " + std::to_string(cfg.blockSize));
    }
    if (static_cast<std::uint64_t>(cfg.blockSize) < minAlignedBlockSize) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "vllm_ascend v0.30.0 hybrid_kda_dsa requires model.block_size >= " +
                std::to_string(minAlignedBlockSize) + " for tp_size=" + std::to_string(cfg.tpSize) +
                ", kv_dtype=" + cfg.kvDtype + ", got " + std::to_string(cfg.blockSize));
    }

    const std::uint32_t scale = cfg.blockSize / kVllmKernelBlockSize;
    const std::uint32_t mainStrideSegments = cfg.vllm.mainKvStrideSplit ? scale : 1U;
    const std::uint32_t idxStrideSegments = cfg.vllm.indexerStrideSplit ? scale : 1U;
    const std::uint64_t mainSliceBytes = mainPerTok * static_cast<std::uint64_t>(cfg.blockSize);
    const std::uint64_t idxSliceBytes =
        static_cast<std::uint64_t>(cfg.blockSize / geom->indexKpool) *
        static_cast<std::uint64_t>(geom->dsa.indexHeadDim) * 2ULL;

    constexpr std::uint32_t kPpRank = 0U;
    auto formatGroupNs = [&](std::uint32_t groupId) {
        return FormatNamespaceName(cfg.baseKvns, "group" + std::to_string(groupId), kPpRank);
    };

    outPlans.clear();

    // group0: Full-history NoPE MLA + BF16 compressed KPool Indexer across all DSA layers + MTP.
    // Verified lexicographical order inside each layer (pool_worker.py:1123):
    //   ".self_attn.attn" < ".self_attn.indexer.k_cache".
    const std::size_t totalDsaLayers = geom->fullAttnLayerIds.size() + cfg.vllm.mtpLayers;
    NamespaceSlicePlan dsaGroup;
    dsaGroup.namespaceName = formatGroupNs(0U);
    for (std::size_t i = 0; i < totalDsaLayers; ++i) {
        AppendSegments(mainSliceBytes, mainStrideSegments, /*maxBytes=*/0ULL, dsaGroup.sliceLengths);
        AppendSegments(idxSliceBytes, idxStrideSegments, /*maxBytes=*/0ULL, dsaGroup.sliceLengths);
    }
    outPlans.emplace_back(std::move(dsaGroup));

    // group1 (AscendIndexerKPoolTailSpec) has prefix_cacheable=False in vLLM-Ascend and is never
    // stored/loaded in Mooncake, while still occupying group_id=1.

    // Mamba KDA groups (group2..): recover max consecutive linear run length and round-robin
    // partition sorted linear layers across groups (glm5next/cache_config.py:315-331).
    // For GLM-5.3-Flash (34 KDA layers, max_run_length=3): group2=12L, group3=11L, group4=11L.
    std::vector<std::uint32_t> sortedLinear = geom->linearLayerIds;
    std::sort(sortedLinear.begin(), sortedLinear.end());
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
        const std::size_t groupLayers =
            (sortedLinear.size() > offset)
                ? ((sortedLinear.size() - 1U - offset) / maxRunLength + 1U)
                : 0U;
        if (groupLayers == 0U) { continue; }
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

using LayoutExpander = Status (*)(const ModelGeometrySpec&, const KvModelConfig&,
                                  const EngineCapabilitySpec&, std::vector<NamespaceSlicePlan>&);

LayoutExpander ResolveLayoutExpander(InferenceEngine engine, std::string_view arch)
{
    if (engine == InferenceEngine::VLLM_ASCEND) {
        if (arch == "dsa") { return &ExpandVllmDsa; }
        if (arch == "dsv4") { return &ExpandVllmDsv4; }
        if (arch == "hybrid_kda_dsa") { return &ExpandVllmHybridKdaDsa; }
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

    const std::string val = Trim(value);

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
        if (!ParseUint32(val, modelConfig.blockSize) || modelConfig.blockSize == 0) {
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
        if (!ParseUint32(val, modelConfig.ppSize) || modelConfig.ppSize == 0) {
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
            const std::string token = Trim(
                comma == std::string::npos ? std::string_view(val).substr(start)
                                           : std::string_view(val).substr(start, comma - start));
            std::uint32_t layers = 0;
            if (!ParseUint32(token, layers) || layers == 0) {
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
        if (!ParseUint32(val, modelConfig.tpSize) || modelConfig.tpSize == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid model.tp_size: " + val);
        }
        return Status::OK();
    }

    // vLLM-Ascend exclusive model.vllm.* keys.
    if (key == "model.vllm.use_layerwise") {
        if (!ParseBool(val, modelConfig.vllm.useLayerwise)) {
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
        if (!ParseUint32(val, modelConfig.vllm.mtpLayers)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.mtp_layers: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.num_speculative_tokens") {
        if (!ParseUint32(val, modelConfig.vllm.numSpeculativeTokens)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.num_speculative_tokens: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.mamba_cache_dtype") {
        modelConfig.vllm.mambaCacheDtype = val;
        return Status::OK();
    }
    if (key == "model.vllm.layerwise_max_transfer_bytes") {
        if (!ParseUint64(val, modelConfig.vllm.layerwiseMaxTransferBytes)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.layerwise_max_transfer_bytes: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.main_kv_stride_split") {
        if (!ParseBool(val, modelConfig.vllm.mainKvStrideSplit)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.main_kv_stride_split: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.indexer_stride_split") {
        if (!ParseBool(val, modelConfig.vllm.indexerStrideSplit)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.indexer_stride_split: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.bulk_coalesced_main_kv") {
        if (!ParseBool(val, modelConfig.vllm.bulkCoalescedMainKv)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.bulk_coalesced_main_kv: " + val);
        }
        return Status::OK();
    }

    // SGLang exclusive model.sglang.* keys.
    if (key == "model.sglang.use_direct_linker") {
        if (!ParseBool(val, modelConfig.sglang.useDirectLinker)) {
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
        if (!ParseUint32(val, modelConfig.sglang.draftLayers)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.sglang.draft_layers: " + val);
        }
        return Status::OK();
    }
    if (key == "model.sglang.draft_kv_dtype") {
        modelConfig.sglang.draftKvDtype = val;
        return Status::OK();
    }
    if (key == "model.sglang.swa_bounded_replay") {
        if (!ParseBool(val, modelConfig.sglang.swaBoundedReplay)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.sglang.swa_bounded_replay: " + val);
        }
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

Status ParseNamespaceValueSizes(std::string_view value,
                                std::unordered_map<std::string, std::size_t>& outSizes,
                                std::vector<std::string>* outOrder)
{
    std::size_t start = 0;
    while (start <= value.size()) {
        const std::size_t comma = value.find(',', start);
        const std::string entry = Trim(
            comma == std::string::npos ? value.substr(start) : value.substr(start, comma - start));
        if (!entry.empty()) {
            const std::size_t colon = entry.rfind(':');
            const std::string namespaceName =
                colon == std::string::npos
                    ? std::string{}
                    : Trim(std::string_view(entry).substr(0, colon));
            const std::string sizeStr =
                colon == std::string::npos
                    ? std::string{}
                    : Trim(std::string_view(entry).substr(colon + 1));
            std::size_t bytes = 0;
            const auto* end = sizeStr.data() + sizeStr.size();
            const auto [rest, err] = std::from_chars(sizeStr.data(), end, bytes);
            if (colon == std::string::npos || namespaceName.empty() || sizeStr.empty() ||
                err != std::errc{} || rest != end || bytes == 0) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "invalid namespace size: " + entry);
            }
            if (!outSizes.emplace(namespaceName, bytes).second) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "duplicate namespace: " + namespaceName);
            }
            if (outOrder != nullptr) { outOrder->push_back(namespaceName); }
        }
        if (comma == std::string::npos) { break; }
        start = comma + 1;
    }
    return Status::OK();
}

Status LoadModelLayoutInputFromFile(const std::string& configPath, KvClientConfig& outConfig,
                                    std::vector<std::string>* outManualOrder)
{
    std::ifstream file(configPath);
    if (!file.is_open()) {
        return Status::Error(StatusCode::NOT_FOUND,
                             "failed to open config file: " + configPath);
    }

    outConfig = KvClientConfig{};
    if (outManualOrder != nullptr) { outManualOrder->clear(); }
    ModelConfigParseTracker tracker;

    std::string line;
    while (std::getline(file, line)) {
        const std::string trimmed = Trim(line);
        if (trimmed.empty() || trimmed[0] == '#') { continue; }
        const std::size_t eq = trimmed.find('=');
        if (eq == std::string::npos) { continue; }
        const std::string key = Trim(std::string_view(trimmed).substr(0, eq));
        const std::string val = Trim(std::string_view(trimmed).substr(eq + 1));

        if (key == "inference.engine") {
            if (val == "vllm_ascend") {
                outConfig.keyResolution.engine = InferenceEngine::VLLM_ASCEND;
            } else if (val == "sglang") {
                outConfig.keyResolution.engine = InferenceEngine::SGLANG;
            } else {
                outConfig.keyResolution.engine = InferenceEngine::GENERIC;
            }
            continue;
        }
        if (key == "client.offset_alignment") {
            const auto* end = val.data() + val.size();
            const auto [rest, err] =
                std::from_chars(val.data(), end, outConfig.offsetAlignmentBytes);
            if (err != std::errc{} || rest != end || outConfig.offsetAlignmentBytes < 0) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "invalid client.offset_alignment: " + val);
            }
            continue;
        }
        if (key == "client.namespace_value_sizes") {
            auto status =
                ParseNamespaceValueSizes(val, outConfig.namespaceValueSizes, outManualOrder);
            if (!status.ok()) { return status; }
            continue;
        }

        bool handled = false;
        auto status =
            TryParseModelConfigKey(key, val, outConfig.modelConfig, tracker, handled);
        if (!status.ok()) { return status; }
    }

    auto status =
        ValidateParsedModelConfig(outConfig.keyResolution.engine, outConfig.modelConfig, tracker);
    if (!status.ok()) { return status; }
    if (!outConfig.modelConfig.Enabled()) {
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

Status InitModelOffsetMaps(
    const KvClientConfig& config,
    std::unordered_map<std::uint32_t, std::size_t>& valueSizesByGnsid,
    std::unordered_map<std::uint32_t, NamespaceOffsetMap>& outOffsetMaps,
    const std::string& specsFileOverride,
    std::vector<std::pair<std::string, std::size_t>>* outOrderedValueSizes)
{
    outOffsetMaps.clear();
    if (outOrderedValueSizes != nullptr) { outOrderedValueSizes->clear(); }
    if (!config.modelConfig.Enabled()) { return Status::OK(); }

    std::vector<NamespaceOffsetMap> orderedMaps;
    auto layoutStatus = ComputeKvOffsetMaps(config.keyResolution.engine, config.modelConfig,
                                            config.offsetAlignmentBytes, outOffsetMaps,
                                            &orderedMaps, specsFileOverride);
    if (!layoutStatus.ok()) { return layoutStatus; }

    for (const auto& nsMap : orderedMaps) {
        auto [it, inserted] = valueSizesByGnsid.emplace(nsMap.gnsid, nsMap.valueSizeBytes);
        if (!inserted && it->second != nsMap.valueSizeBytes) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "configured namespace_value_sizes mismatches computed model layout size for '" +
                    nsMap.namespaceName + "': configured=" + std::to_string(it->second) +
                    " computed=" + std::to_string(nsMap.valueSizeBytes));
        }
        if (outOrderedValueSizes != nullptr) {
            outOrderedValueSizes->emplace_back(nsMap.namespaceName, nsMap.valueSizeBytes);
        }
    }

    // sglang v0.5.23 MooncakeStore.__init__ unconditionally writes/reads a 4096-byte warmup
    // object on baseKvns (no _cp/_pp/_pool suffix). Register and cross-check identically to model
    // namespaces so CLI (kv_ns_size_tool) and runtime Init stay 100% consistent.
    if (config.keyResolution.engine == InferenceEngine::SGLANG &&
        !config.modelConfig.baseKvns.empty()) {
        auto [it, inserted] = valueSizesByGnsid.emplace(ComputeNamespaceGnsid(config.modelConfig.baseKvns),
                                                        kSglangWarmupObjectBytes);
        if (!inserted && it->second != kSglangWarmupObjectBytes) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "configured namespace_value_sizes mismatches sglang warmup size for '" +
                    config.modelConfig.baseKvns + "': configured=" + std::to_string(it->second) +
                    " expected=" + std::to_string(kSglangWarmupObjectBytes));
        }
        if (outOrderedValueSizes != nullptr) {
            outOrderedValueSizes->emplace_back(config.modelConfig.baseKvns,
                                               kSglangWarmupObjectBytes);
        }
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

std::uint32_t ComputeNamespaceGnsid(std::string_view kvns)
{
    return XXH32(kvns.data(), kvns.size(), kNamespaceHashSeed);
}

}  // namespace kv
