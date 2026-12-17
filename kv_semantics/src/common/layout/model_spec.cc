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
#include "model_spec.h"
#include <numeric>
#include <string_view>
#include <utility>
#include "parser_common.h"

namespace kv {
namespace {

ModelGeometrySpec BuildGlmDsaSpec()
{
    ModelGeometrySpec spec;
    spec.numHiddenLayers = 78;
    spec.numNextnPredictLayers = 1;

    DsaGeometrySpec geom;
    geom.kvLoraRank = 512;
    geom.qkRopeHeadDim = 64;
    geom.indexHeadDim = 128;
    spec.geometry = geom;

    spec.vllm.supportsLayerwise = true;
    spec.vllm.indexerLayerIndices = {0,  1,  2,  6,  10, 14, 18, 22, 26, 30, 34,
                                     38, 42, 46, 50, 54, 58, 62, 66, 70, 74};

    spec.sglang.supportsDirectLinker = true;
    return spec;
}

ModelGeometrySpec BuildGlmFlashSpec()
{
    ModelGeometrySpec spec;
    spec.numHiddenLayers = 45;
    spec.numNextnPredictLayers = 1;

    HybridKdaDsaGeometrySpec geom;
    geom.dsa.kvLoraRank = 512;
    geom.dsa.qkRopeHeadDim = 0;
    geom.dsa.indexHeadDim = 128;
    geom.indexKpool = 4;
    geom.linearNumHeads = 64;
    geom.linearHeadDim = 128;
    geom.linearConvKernelDim = 4;
    geom.fullAttnLayerIds = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43};
    spec.geometry = std::move(geom);
    return spec;
}

ModelGeometrySpec BuildDeepseekV41FlashSpec()
{
    ModelGeometrySpec spec;
    spec.numHiddenLayers = 40;
    spec.numNextnPredictLayers = 3;

    Dsv4GeometrySpec geom;
    geom.headDim = 512;
    geom.indexHeadDim = 128;
    geom.kvSources = {
        {2,  2, false},
        {8,  2, false},
        {14, 2, false},
        {20, 1, true },
    };
    spec.geometry = std::move(geom);

    spec.sglang.supportsDirectLinker = true;
    return spec;
}

const ModelGeometrySpec* GetModelSpec(std::string_view name)
{
    if (name == "glm-5.2" || name == "glm-5.3") {
        static const ModelGeometrySpec spec = BuildGlmDsaSpec();
        return &spec;
    }
    if (name == "glm-5.3-flash") {
        static const ModelGeometrySpec spec = BuildGlmFlashSpec();
        return &spec;
    }
    if (name == "deepseek-v4.1-flash") {
        static const ModelGeometrySpec spec = BuildDeepseekV41FlashSpec();
        return &spec;
    }
    return nullptr;
}

Status ValidateSglangOptions(const SglangModelOptions& options, const ModelGeometrySpec& spec)
{
    const auto backend = options.attentionBackend;
    const auto layout = options.kvLayout;
    if (!std::holds_alternative<Dsv4GeometrySpec>(spec.geometry)) {
        if (layout != SglangKvLayout::UNSPECIFIED) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "model.sglang.kv_layout is only supported for DeepSeek-V4.1-Flash");
        }
        if (backend == SglangAttentionBackend::FLASHMLA_MEGA) {
            return Status::Error(
                StatusCode::UNSUPPORTED,
                "model.sglang.attention_backend=flashmla_mega is unsupported for DSA");
        }
        return Status::OK();
    }
    if (backend == SglangAttentionBackend::TRTLLM) {
        if (layout != SglangKvLayout::UNSPECIFIED && layout != SglangKvLayout::UNIFORM_FP8) {
            return Status::Error(StatusCode::UNSUPPORTED,
                                 "trtllm only supports model.sglang.kv_layout=uniform_fp8");
        }
        return Status::OK();
    }
    if (backend != SglangAttentionBackend::FLASHMLA &&
        backend != SglangAttentionBackend::FLASHMLA_MEGA) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "DeepSeek-V4.1-Flash requires "
                             "model.sglang.attention_backend=flashmla, flashmla_mega or trtllm");
    }
    if (layout == SglangKvLayout::UNSPECIFIED) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "FP8 alone does not determine the packed layout. Set model.sglang.kv_layout");
    }
    if (layout == SglangKvLayout::UNIFORM_FP8) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "model.sglang.kv_layout=uniform_fp8 requires model.sglang.attention_backend=trtllm");
    }
    if (backend == SglangAttentionBackend::FLASHMLA_MEGA && layout == SglangKvLayout::V4) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "flashmla_mega does not support model.sglang.kv_layout=v4");
    }
    return Status::OK();
}

Status ValidateEngineSupport(InferenceEngine engine, const KvModelConfig& modelConfig,
                             const ModelGeometrySpec& spec)
{
    if (engine == InferenceEngine::VLLM_ASCEND) {
        if (modelConfig.useLayerwise && !spec.vllm.supportsLayerwise) {
            return Status::Error(StatusCode::UNSUPPORTED,
                                 "model '" + modelConfig.name +
                                     "' does not support vllm_ascend layerwise "
                                     "(set model.use_layerwise=false for bulk mode)");
        }
        if (!modelConfig.useLayerwise && modelConfig.vllm.layerwiseMaxTransferBytes > 0) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "model.vllm.layerwise_max_transfer_bytes requires model.use_layerwise=true");
        }
    } else if (!spec.sglang.supportsDirectLinker) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "SGLang Direct Linker is not supported for model '" + modelConfig.name + "'");
    }
    const bool hardwareLayout = engine == InferenceEngine::VLLM_ASCEND &&
                                std::holds_alternative<Dsv4GeometrySpec>(spec.geometry);
    if (!hardwareLayout && modelConfig.kvCacheDtype == CacheDtype::UNSPECIFIED) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.kv_cache_dtype is required");
    }
    if (engine == InferenceEngine::SGLANG) {
        return ValidateSglangOptions(modelConfig.sglang, spec);
    }
    return Status::OK();
}

Status ValidatePipeline(const KvModelConfig& cfg, const ModelGeometrySpec& spec)
{
    if (cfg.ppSize > spec.numHiddenLayers) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.pp_size must be in [1, num_hidden_layers]");
    }
    if (cfg.ppSize > 1 && !std::holds_alternative<DsaGeometrySpec>(spec.geometry)) {
        return Status::Error(StatusCode::UNSUPPORTED, cfg.name + " only supports model.pp_size=1");
    }
    if (cfg.ppLayerCounts.empty()) { return Status::OK(); }
    const auto total =
        std::accumulate(cfg.ppLayerCounts.begin(), cfg.ppLayerCounts.end(), std::uint64_t{0});
    if (total != spec.numHiddenLayers) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "sum(model.pp_layer_counts) must equal num_hidden_layers");
    }
    return Status::OK();
}

Status ValidateModelOptions(const KvModelConfig& modelConfig, const ModelGeometrySpec& spec)
{
    if (modelConfig.mtpLayers > spec.numNextnPredictLayers) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.mtp_layers exceeds model num_nextn_predict_layers");
    }
    if (std::holds_alternative<HybridKdaDsaGeometrySpec>(spec.geometry)) {
        // vLLM-Ascend glm5next/kda.py reserves one of eight recurrent slots for verification.
        constexpr std::uint32_t kMaxSpeculativeTokens = 7;
        const auto tokens = modelConfig.vllm.numSpeculativeTokens;
        const bool mtpEnabled = modelConfig.mtpLayers > 0;
        const bool speculativeEnabled = tokens > 0;
        if (mtpEnabled != speculativeEnabled || tokens > kMaxSpeculativeTokens) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "GLM-5.3-Flash MTP requires model.mtp_layers=1 and "
                                 "model.vllm.num_speculative_tokens in [1, 7], or both zero");
        }
    }
    if (modelConfig.sglang.draftKvDtype != CacheDtype::UNSPECIFIED && modelConfig.mtpLayers == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.sglang.draft_kv_dtype requires model.mtp_layers > 0");
    }
    if (modelConfig.vllm.swaBoundedReplay &&
        !std::holds_alternative<Dsv4GeometrySpec>(spec.geometry)) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "model.vllm.swa_bounded_replay is only supported for DeepSeek-V4.1-Flash");
    }
    return Status::OK();
}

}  // namespace

Status ResolveModelSpec(InferenceEngine engine, const KvModelConfig& modelConfig,
                        const ModelGeometrySpec*& outSpec)
{
    outSpec = nullptr;
    if (engine != InferenceEngine::VLLM_ASCEND && engine != InferenceEngine::SGLANG) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "model offset mapping requires inference.engine=vllm_ascend or sglang");
    }

    const auto* spec = GetModelSpec(ToLower(modelConfig.name));
    if (spec == nullptr) {
        if (!modelConfig.Enabled()) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "model.name is required");
        }
        return Status::Error(StatusCode::UNSUPPORTED,
                             "model '" + modelConfig.name + "' has no built-in KV layout");
    }

    auto status = ValidateEngineSupport(engine, modelConfig, *spec);
    if (!status.ok()) { return status; }
    status = ValidatePipeline(modelConfig, *spec);
    if (!status.ok()) { return status; }
    status = ValidateModelOptions(modelConfig, *spec);
    if (!status.ok()) { return status; }

    outSpec = spec;
    return Status::OK();
}

}  // namespace kv
