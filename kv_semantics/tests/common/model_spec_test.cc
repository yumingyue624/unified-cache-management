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
#include <gtest/gtest.h>

namespace kv {
namespace {

TEST(ModelSpecTest, ResolvesBuiltInGeometryAndEngineCapabilities)
{
    KvModelConfig cfg;
    const ModelGeometrySpec* spec = nullptr;

    cfg.name = "GLM-5.2";
    ASSERT_TRUE(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec).ok());
    ASSERT_NE(spec, nullptr);
    EXPECT_EQ(spec->numHiddenLayers, 78U);
    ASSERT_TRUE(std::holds_alternative<DsaGeometrySpec>(spec->geometry));
    EXPECT_EQ(std::get<DsaGeometrySpec>(spec->geometry).kvLoraRank, 512U);
    ASSERT_TRUE(spec->vllm.has_value());
    EXPECT_TRUE(spec->vllm->supportsLayerwise);
    EXPECT_EQ(spec->vllm->indexerLayerIndices.size(), 21U);

    cfg.name = "glm-5.3";
    ASSERT_TRUE(ResolveModelSpec(InferenceEngine::SGLANG, cfg, spec).ok());
    ASSERT_NE(spec, nullptr);
    ASSERT_TRUE(spec->sglang.has_value());
    EXPECT_TRUE(spec->sglang->supportsDirectLinker);

    cfg.name = "glm-5.3-flash";
    cfg.vllm.useLayerwise = false;
    ASSERT_TRUE(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec).ok());
    ASSERT_NE(spec, nullptr);
    ASSERT_TRUE(std::holds_alternative<HybridKdaDsaGeometrySpec>(spec->geometry));
    EXPECT_EQ(std::get<HybridKdaDsaGeometrySpec>(spec->geometry).fullAttnLayerIds.size(), 11U);
    EXPECT_FALSE(spec->sglang.has_value());
    EXPECT_EQ(ResolveModelSpec(InferenceEngine::SGLANG, cfg, spec).code, StatusCode::UNSUPPORTED);
    EXPECT_EQ(spec, nullptr);

    cfg.name = "deepseek-v4.1-flash";
    ASSERT_TRUE(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec).ok());
    ASSERT_NE(spec, nullptr);
    ASSERT_TRUE(std::holds_alternative<Dsv4GeometrySpec>(spec->geometry));
    const auto& geometry = std::get<Dsv4GeometrySpec>(spec->geometry);
    ASSERT_EQ(geometry.kvSources.size(), 4U);
    EXPECT_EQ(geometry.kvSources[0].layerId, 2U);
    EXPECT_EQ(geometry.kvSources[0].compressRatio, 2U);
    EXPECT_FALSE(geometry.kvSources[0].hasFoldedCandidate);
    EXPECT_EQ(geometry.kvSources[3].layerId, 20U);
    EXPECT_EQ(geometry.kvSources[3].compressRatio, 1U);
    EXPECT_TRUE(geometry.kvSources[3].hasFoldedCandidate);
    cfg.vllm.useLayerwise = true;
    EXPECT_EQ(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec).code,
              StatusCode::UNSUPPORTED);
}

TEST(ModelSpecTest, RejectsUnknownModelAndDisabledModes)
{
    KvModelConfig cfg;
    const ModelGeometrySpec* spec = nullptr;
    EXPECT_EQ(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec).code,
              StatusCode::INVALID_ARGUMENT);
    cfg.name = "unknown";
    EXPECT_EQ(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, cfg, spec).code,
              StatusCode::UNSUPPORTED);
    cfg.name = "glm-5.2";
    cfg.sglang.useDirectLinker = false;
    EXPECT_EQ(ResolveModelSpec(InferenceEngine::SGLANG, cfg, spec).code, StatusCode::UNSUPPORTED);
    EXPECT_EQ(ResolveModelSpec(InferenceEngine::GENERIC, cfg, spec).code,
              StatusCode::INVALID_ARGUMENT);
}

}  // namespace
}  // namespace kv
