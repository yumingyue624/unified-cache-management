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
#include <string_view>
#include <utility>
#include "config_value.h"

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

    VllmEngineSpec vllm;
    vllm.supportsLayerwise = true;
    vllm.indexerLayerIndices = {0,  1,  2,  6,  10, 14, 18, 22, 26, 30, 34,
                                38, 42, 46, 50, 54, 58, 62, 66, 70, 74};
    spec.vllm = std::move(vllm);

    SglangEngineSpec sglang;
    sglang.supportsDirectLinker = true;
    spec.sglang = sglang;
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

    spec.vllm = VllmEngineSpec{};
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
        {2, 2, false},
        {8, 2, false},
        {14, 2, false},
        {20, 1, true},
    };
    spec.geometry = std::move(geom);

    spec.vllm = VllmEngineSpec{};

    SglangEngineSpec sglang;
    sglang.supportsDirectLinker = true;
    spec.sglang = sglang;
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

Status ValidateEngineSupport(InferenceEngine engine, const KvModelConfig& modelConfig,
                             const ModelGeometrySpec& spec)
{
    if (engine == InferenceEngine::VLLM_ASCEND) {
        if (!spec.vllm.has_value()) {
            return Status::Error(
                StatusCode::UNSUPPORTED,
                "engine 'vllm_ascend' is not supported for model '" + modelConfig.name + "'");
        }
        if (modelConfig.vllm.useLayerwise && !spec.vllm->supportsLayerwise) {
            return Status::Error(StatusCode::UNSUPPORTED,
                                 "model '" + modelConfig.name +
                                     "' does not support vllm_ascend layerwise "
                                     "(set model.vllm.use_layerwise=false for bulk mode)");
        }
        return Status::OK();
    }
    if (engine == InferenceEngine::SGLANG) {
        if (!spec.sglang.has_value()) {
            return Status::Error(
                StatusCode::UNSUPPORTED,
                "engine 'sglang' is not supported for model '" + modelConfig.name + "'");
        }
        if (!modelConfig.sglang.useDirectLinker) {
            return Status::Error(StatusCode::UNSUPPORTED,
                                 "sglang model offset mapping currently requires "
                                 "model.sglang.use_direct_linker=true");
        }
        if (!spec.sglang->supportsDirectLinker) {
            return Status::Error(
                StatusCode::UNSUPPORTED,
                "model '" + modelConfig.name + "' does not support sglang direct_linker");
        }
        return Status::OK();
    }
    return Status::Error(StatusCode::INVALID_ARGUMENT,
                         "model offset mapping requires inference.engine=vllm_ascend or sglang");
}

}  // namespace

Status ResolveModelSpec(InferenceEngine engine, const KvModelConfig& modelConfig,
                        const ModelGeometrySpec*& outSpec)
{
    outSpec = nullptr;
    if (!modelConfig.Enabled()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.name is required");
    }
    if (engine != InferenceEngine::VLLM_ASCEND && engine != InferenceEngine::SGLANG) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "model offset mapping requires inference.engine=vllm_ascend or sglang");
    }

    const auto* spec = GetModelSpec(ToLower(modelConfig.name));
    if (spec == nullptr) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "model '" + modelConfig.name + "' has no built-in KV layout");
    }

    auto status = ValidateEngineSupport(engine, modelConfig, *spec);
    if (!status.ok()) { return status; }

    outSpec = spec;
    return Status::OK();
}

}  // namespace kv
