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
#include <algorithm>
#include <cctype>
#include <string_view>
#include <utility>

namespace kv {
namespace {

std::string ToLower(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return value;
}

const ModelGeometrySpec* FindModelSpec(std::string_view name)
{
    static const ModelGeometrySpec glmDsa{
        "dsa",
        78,
        1,
        DsaGeometrySpec{512, 64, 128},
        {{"vllm_ascend", {true, false, {0,  1,  2,  6,  10, 14, 18, 22, 26, 30, 34,
                                        38, 42, 46, 50, 54, 58, 62, 66, 70, 74}}},
                        {"sglang", {false, true, {}}}},
    };
    static const ModelGeometrySpec glmFlash{
        "hybrid_kda_dsa",
        45,
        1,
        HybridKdaDsaGeometrySpec{
                                 DsaGeometrySpec{512, 0, 128},
                                 4,    // index K pooling
            64,   // linear attention heads
            128,  // linear head dimension
            4,    // convolution kernel width
            {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43},
                                 {0,  1,  2,  4,  5,  6,  8,  9,  10, 12, 13, 14, 16, 17, 18, 20, 21,
             22, 24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38, 40, 41, 42, 44},
                                 },
        {{"vllm_ascend", {false, false, {}}}, {"sglang", {false, false, {}}}},
    };
    static const ModelGeometrySpec deepseekFlash{
        "dsv4",
        40,
        3,
        Dsv4GeometrySpec{
                         512,  // KV head dimension
            128,  // index head dimension
            {0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
             1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
                         {2, 8, 14, 20},  // KV source layers
            20,              // candidate source layer
        },
        {{"vllm_ascend", {false, false, {}}}, {"sglang", {false, true, {}}}},
    };

    static const std::pair<std::string_view, const ModelGeometrySpec*> models[] = {
        {"glm-5.2",             &glmDsa       },
        {"glm-5.3",             &glmDsa       },
        {"glm-5.3-flash",       &glmFlash     },
        {"deepseek-v4.1-flash", &deepseekFlash},
    };
    for (const auto& [modelName, spec] : models) {
        if (name == modelName) { return spec; }
    }
    return nullptr;
}

Status EngineToKey(InferenceEngine engine, std::string& outEngineKey)
{
    switch (engine) {
        case InferenceEngine::VLLM_ASCEND: outEngineKey = "vllm_ascend"; return Status::OK();
        case InferenceEngine::SGLANG: outEngineKey = "sglang"; return Status::OK();
        default:
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "model offset mapping requires inference.engine=vllm_ascend or sglang");
    }
}

Status ValidateEngineCapabilities(InferenceEngine engine, const KvModelConfig& modelConfig,
                                  const EngineCapabilitySpec& engineSpec)
{
    if (engine == InferenceEngine::VLLM_ASCEND) {
        if (modelConfig.vllm.useLayerwise && !engineSpec.supportsLayerwise) {
            return Status::Error(StatusCode::UNSUPPORTED,
                                 "model '" + modelConfig.name +
                                     "' does not support vllm_ascend layerwise "
                                     "(set model.vllm.use_layerwise=false for bulk mode)");
        }
        return Status::OK();
    }
    if (engine == InferenceEngine::SGLANG) {
        if (!modelConfig.sglang.useDirectLinker) {
            return Status::Error(StatusCode::UNSUPPORTED,
                                 "sglang model offset mapping currently requires "
                                 "model.sglang.use_direct_linker=true");
        }
        if (!engineSpec.supportsDirectLinker) {
            return Status::Error(
                StatusCode::UNSUPPORTED,
                "model '" + modelConfig.name + "' does not support sglang direct_linker");
        }
        return Status::OK();
    }
    return Status::Error(StatusCode::INVALID_ARGUMENT, "unsupported inference engine");
}

}  // namespace

Status ResolveModelSpec(InferenceEngine engine, const KvModelConfig& modelConfig,
                        ModelGeometrySpec& outSpec, EngineCapabilitySpec& outEngineSpec)
{
    if (!modelConfig.Enabled()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.name is required");
    }

    std::string engineKey;
    auto status = EngineToKey(engine, engineKey);
    if (!status.ok()) { return status; }

    const auto* spec = FindModelSpec(ToLower(modelConfig.name));
    if (spec == nullptr) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "model '" + modelConfig.name + "' has no built-in KV layout");
    }

    const auto engineIt = spec->engines.find(engineKey);
    if (engineIt == spec->engines.end()) {
        return Status::Error(
            StatusCode::UNSUPPORTED,
            "engine '" + engineKey + "' is not supported for model '" + modelConfig.name + "'");
    }

    status = ValidateEngineCapabilities(engine, modelConfig, engineIt->second);
    if (!status.ok()) { return status; }

    outSpec = *spec;
    outEngineSpec = engineIt->second;
    return Status::OK();
}

}  // namespace kv
