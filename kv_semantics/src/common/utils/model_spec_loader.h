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
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include "kv_types.h"

namespace kv {

// Explicit engine transport path binding declared in config/model-configs.json.
struct ModelPathRule {
    std::string rule;
    std::uint32_t indexerActiveLayers{0};
    std::vector<std::uint32_t> indexerLayerIndices;
};

// Pure declarative model geometry + supported engine transport paths (Layer 1).
struct ModelGeometrySpec {
    std::string name;
    std::uint32_t numHiddenLayers{0};
    std::uint32_t kvLoraRank{0};
    std::uint32_t qkRopeHeadDim{0};
    std::uint32_t indexHeadDim{0};
    std::uint32_t numKeyValueHeads{0};
    std::uint32_t headDim{0};
    std::uint32_t slidingWindow{0};
    std::vector<std::uint32_t> compressRatios;
    std::unordered_map<std::string, ModelPathRule> paths;
};

using ModelSpecRegistry = std::unordered_map<std::string, ModelGeometrySpec>;

// Resolves the packaged config/model-configs.json path relative to libkv_layout.so.
Status ResolveDefaultModelConfigsPath(std::string& outPath);

// Parses a model-configs.json file into an in-memory registry.
Status LoadModelSpecsFromFile(const std::string& filePath, ModelSpecRegistry& registry);

// Resolves a whitelisted model and explicit engine transport path rule.
// Returns StatusCode::UNSUPPORTED when either the model or transport path is not declared.
Status ResolveModelSpec(InferenceEngine engine, const KvModelConfig& modelConfig,
                        ModelGeometrySpec& outSpec, ModelPathRule& outRule,
                        const std::string& specsFileOverride = "");

}  // namespace kv
