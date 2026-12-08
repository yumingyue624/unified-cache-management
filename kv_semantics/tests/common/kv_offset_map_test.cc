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
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>
#include "kv_offset_map.h"
#include "kv_types.h"
#include "model_spec_loader.h"
#include "namespace_utils.h"
#include "task/task_manager.h"

namespace kv::test {
namespace {

KvModelConfig MakeGlm52VllmConfig(bool useLayerwise = true)
{
    KvModelConfig cfg;
    cfg.name = "glm-5.2";
    cfg.baseKvns = "tenant-a";
    cfg.blockSize = 128;
    cfg.kvDtype = "c8";
    cfg.indexerDtype = "int8";
    cfg.ppSize = 1;
    cfg.vllm.useLayerwise = useLayerwise;
    return cfg;
}

KvModelConfig MakeGlm52SglangConfig()
{
    KvModelConfig cfg;
    cfg.name = "glm-5.2";
    cfg.baseKvns = "tenant-a";
    cfg.blockSize = 64;
    cfg.kvDtype = "fp8_e4m3";
    cfg.indexerDtype = "fp8_e4m3";
    cfg.ppSize = 1;
    cfg.sglang.useDirectLinker = true;
    cfg.sglang.attnBackend = "flashmla";
    return cfg;
}

TEST(KvOffsetMapTest, Glm52VllmAscendLayerwiseMatchesExactLayout)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    std::vector<NamespaceOffsetMap> ordered;
    const auto status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, MakeGlm52VllmConfig(true),
                                            kAlignmentBytes, mapsByGnsid, &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(ordered.size(), 1U);

    const auto& nsMap = ordered[0];
    EXPECT_EQ(nsMap.namespaceName, "tenant-a");
    EXPECT_EQ(nsMap.gnsid, HashNamespace("tenant-a"));
    EXPECT_EQ(nsMap.valueSizeBytes, 6904320U);
    EXPECT_FALSE(nsMap.isIdentity);
    EXPECT_EQ(nsMap.offsetMap.size(), 120U);

    // Layer 0: main KV (83,968), indexer K (16,384), indexer scale (256 -> +256 pad).
    EXPECT_EQ(nsMap.offsetMap.at(0U).asuOffset, 0U);
    EXPECT_EQ(nsMap.offsetMap.at(0U).expectedLength, 83968U);
    EXPECT_EQ(nsMap.offsetMap.at(83968U).asuOffset, 83968U);
    EXPECT_EQ(nsMap.offsetMap.at(83968U).expectedLength, 16384U);
    EXPECT_EQ(nsMap.offsetMap.at(100352U).asuOffset, 100352U);
    EXPECT_EQ(nsMap.offsetMap.at(100352U).expectedLength, 256U);

    // Layer 1 starts shifted by +256 B; Layer 2 starts shifted by +512 B.
    EXPECT_EQ(nsMap.offsetMap.at(100608U).asuOffset, 100864U);
    EXPECT_EQ(nsMap.offsetMap.at(100608U).expectedLength, 83968U);
    EXPECT_EQ(nsMap.offsetMap.at(201216U).asuOffset, 201728U);
    EXPECT_EQ(nsMap.offsetMap.at(201216U).expectedLength, 83968U);

    // Last slice (Layer 77 main KV): raw=6,814,976 -> asu=6,820,352 (21 * 256 = +5,376 B).
    EXPECT_EQ(nsMap.offsetMap.at(6814976U).asuOffset, 6820352U);
    EXPECT_EQ(nsMap.offsetMap.at(6814976U).expectedLength, 83968U);
}

TEST(KvOffsetMapTest, Glm52VllmAscendBulkUsesGroupAndPpNamespace)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    std::vector<NamespaceOffsetMap> ordered;
    const auto status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, MakeGlm52VllmConfig(false),
                                            kAlignmentBytes, mapsByGnsid, &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(ordered.size(), 1U);
    EXPECT_EQ(ordered[0].namespaceName, "tenant-a_group0_pp0");
    EXPECT_EQ(ordered[0].valueSizeBytes, 6904320U);
    EXPECT_EQ(ordered[0].offsetMap.size(), 120U);
}

TEST(KvOffsetMapTest, Glm52SglangDirectLinkerFlashMlaTrtllmAndFp4)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    std::vector<NamespaceOffsetMap> ordered;
    auto cfg = MakeGlm52SglangConfig();
    auto status = ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, kAlignmentBytes, mapsByGnsid,
                                      &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(ordered.size(), 2U);

    // Main KV: 78 * 41,984 = 3,274,752 B (all 512B-aligned, retains map for uniform validation).
    EXPECT_EQ(ordered[0].namespaceName, "tenant-a_k_pp0");
    EXPECT_EQ(ordered[0].valueSizeBytes, 3274752U);
    EXPECT_TRUE(ordered[0].isIdentity);
    EXPECT_EQ(ordered[0].offsetMap.size(), 78U);
    EXPECT_EQ(ordered[0].offsetMap.at(41984U).asuOffset, 41984U);

    // Indexer: 77 * 8,704 + 8,448 = 678,656 B (last slice unpadded).
    EXPECT_EQ(ordered[1].namespaceName, "tenant-a_indexer_pp0");
    EXPECT_EQ(ordered[1].valueSizeBytes, 678656U);
    EXPECT_FALSE(ordered[1].isIdentity);
    EXPECT_EQ(ordered[1].offsetMap.size(), 78U);
    EXPECT_EQ(ordered[1].offsetMap.at(8448U).asuOffset, 8704U);
    EXPECT_EQ(ordered[1].offsetMap.at(650496U).asuOffset, 670208U);

    // TRTLLM backend (640 B/token -> 40,960 B/slice) + FP4 indexer (68 B/token -> 4,352 B/slice).
    cfg.sglang.attnBackend = "trtllm";
    cfg.indexerDtype = "fp4";
    status = ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, kAlignmentBytes, mapsByGnsid,
                                 &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(ordered[0].valueSizeBytes, 78U * 40960U);
    EXPECT_EQ(ordered[1].valueSizeBytes, 77U * 4608U + 4352U);
}

TEST(KvOffsetMapTest, Glm52SglangPackedMtpHeterogeneousDraft)
{
    auto cfg = MakeGlm52SglangConfig();
    cfg.sglang.draftMode = "packed_mtp";
    cfg.sglang.draftLayers = 1;
    cfg.sglang.draftKvDtype = "bf16";  // 1,152 B/tok * 64 = 73,728 B appended to _k_pp0.

    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    std::vector<NamespaceOffsetMap> ordered;
    const auto status =
        ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, kAlignmentBytes, mapsByGnsid, &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(ordered.size(), 2U);
    EXPECT_EQ(ordered[0].offsetMap.size(), 79U);
    EXPECT_EQ(ordered[0].valueSizeBytes, 78U * 41984U + 73728U);
    EXPECT_EQ(ordered[0].offsetMap.at(78U * 41984U).expectedLength, 73728U);
    EXPECT_EQ(ordered[1].offsetMap.size(), 79U);
    EXPECT_EQ(ordered[1].valueSizeBytes, 78U * 8704U + 8448U);
}

TEST(KvOffsetMapTest, Glm53ReusesDsaExpandersViaDataOnly)
{
    auto vllmCfg = MakeGlm52VllmConfig(true);
    vllmCfg.name = "glm-5.3";
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    std::vector<NamespaceOffsetMap> ordered;
    auto status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmCfg, kAlignmentBytes,
                                      mapsByGnsid, &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(ordered[0].valueSizeBytes, 6904320U);

    auto sglangCfg = MakeGlm52SglangConfig();
    sglangCfg.name = "glm-5.3";
    status = ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, kAlignmentBytes, mapsByGnsid,
                                 &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(ordered[0].valueSizeBytes, 3274752U);
    EXPECT_EQ(ordered[1].valueSizeBytes, 678656U);
}

TEST(KvOffsetMapTest, DeepSeekV41FlashRejectsVllmLayerwiseAndSupportsBulkAndSglang)
{
    KvModelConfig vllmLayerwise;
    vllmLayerwise.name = "deepseek-v4.1-flash";
    vllmLayerwise.baseKvns = "tenant-a";
    vllmLayerwise.blockSize = 128;
    vllmLayerwise.kvDtype = "bf16";
    vllmLayerwise.vllm.useLayerwise = true;

    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    auto status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmLayerwise, kAlignmentBytes,
                                      mapsByGnsid);
    EXPECT_EQ(status.code, StatusCode::UNSUPPORTED);

    // vLLM-Ascend bulk (use_layerwise=false) succeeds with multi-group namespaces.
    vllmLayerwise.vllm.useLayerwise = false;
    vllmLayerwise.vllm.hardwareProfile = "a2_a3";
    std::vector<NamespaceOffsetMap> ordered;
    status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmLayerwise, kAlignmentBytes,
                                 mapsByGnsid, &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(ordered.size(), 3U);
    EXPECT_EQ(ordered[0].namespaceName, "tenant-a_group0_pp0");
    EXPECT_EQ(ordered[1].namespaceName, "tenant-a_group1_pp0");
    EXPECT_EQ(ordered[2].namespaceName, "tenant-a_group2_pp0");

    // SGLang Direct Linker succeeds with C1/C2 + SWA pools.
    KvModelConfig sglangCfg;
    sglangCfg.name = "deepseek-v4.1-flash";
    sglangCfg.baseKvns = "tenant-a";
    sglangCfg.blockSize = 64;
    sglangCfg.kvDtype = "fp8_e4m3";
    sglangCfg.sglang.useDirectLinker = true;
    status = ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, kAlignmentBytes, mapsByGnsid,
                                 &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(ordered.size(), 5U);
    EXPECT_EQ(ordered[0].namespaceName, "tenant-a_c1_k_pp0");
    EXPECT_EQ(ordered[1].namespaceName, "tenant-a_c1_indexer_pp0");
    EXPECT_EQ(ordered[2].namespaceName, "tenant-a_c2_k_pp0");
    EXPECT_EQ(ordered[3].namespaceName, "tenant-a_c2_indexer_pp0");
    EXPECT_EQ(ordered[4].namespaceName, "tenant-a_swa_pp0");
}

TEST(KvOffsetMapTest, BuildOffsetMapsRejectsZeroLengthOverflowAndDuplicateNamespace)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;

    // Zero-length slice rejected.
    EXPECT_EQ(BuildOffsetMaps({{"ns-a", {1024, 0, 1024}}}, 512, maps).code,
              StatusCode::INVALID_ARGUMENT);

    // Uint32 protocol offset overflow caught safely via uint64 accumulation.
    const std::uint64_t halfMax =
        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) / 2ULL + 1024ULL;
    EXPECT_EQ(BuildOffsetMaps({{"ns-big", {halfMax, halfMax}}}, 512, maps).code,
              StatusCode::INVALID_ARGUMENT);

    // Duplicate namespace rejected.
    EXPECT_EQ(BuildOffsetMaps({{"ns-dup", {1024}}, {"ns-dup", {2048}}}, 512, maps).code,
              StatusCode::INVALID_ARGUMENT);
}

TEST(KvOffsetMapTest, ConfigParserEnforcesEngineIsolationAndRequiredModelName)
{
    const std::string path = "kv-offset-map-config-test.conf";

    // Cross-engine key mismatch rejected (model.sglang.* with inference.engine=vllm_ascend).
    {
        std::ofstream file(path);
        file << "inference.engine=vllm_ascend\n"
             << "model.name=glm-5.2\n"
             << "model.base_kvns=tenant-a\n"
             << "model.block_size=128\n"
             << "model.kv_dtype=c8\n"
             << "model.sglang.attn_backend=flashmla\n";
    }
    KvClientConfig cfg;
    EXPECT_EQ(KvClientConfig::LoadFromFile(path, cfg).code, StatusCode::INVALID_ARGUMENT);

    // Missing model.name when other model.* keys are present is rejected.
    {
        std::ofstream file(path);
        file << "inference.engine=vllm_ascend\n"
             << "model.block_size=128\n";
    }
    EXPECT_EQ(KvClientConfig::LoadFromFile(path, cfg).code, StatusCode::INVALID_ARGUMENT);

    // Valid partitioned config parses cleanly.
    {
        std::ofstream file(path);
        file << "inference.engine=vllm_ascend\n"
             << "client.offset_alignment=512\n"
             << "model.name=glm-5.2\n"
             << "model.base_kvns=tenant-a\n"
             << "model.block_size=128\n"
             << "model.kv_dtype=c8\n"
             << "model.pp_size=2\n"
             << "model.pp_layer_counts=40,38\n"
             << "model.vllm.use_layerwise=true\n";
    }
    ASSERT_TRUE(KvClientConfig::LoadFromFile(path, cfg).ok());
    EXPECT_TRUE(cfg.modelConfig.Enabled());
    EXPECT_EQ(cfg.modelConfig.name, "glm-5.2");
    ASSERT_EQ(cfg.modelConfig.ppLayerCounts.size(), 2U);
    EXPECT_EQ(cfg.modelConfig.ppLayerCounts[0], 40U);
    EXPECT_EQ(cfg.modelConfig.ppLayerCounts[1], 38U);

    std::remove(path.c_str());
}

TEST(KvOffsetMapTest, HotPathAlignWithOffsetMapSupportsOutOfOrderStrictLengthAndWarmupPassthrough)
{
    KvClientConfig clientCfg;
    clientCfg.keyResolution.engine = InferenceEngine::SGLANG;
    clientCfg.offsetAlignmentBytes = kAlignmentBytes;
    clientCfg.modelConfig = MakeGlm52SglangConfig();

    std::unordered_map<std::uint32_t, NamespaceOffsetMap> offsetMaps;
    ASSERT_TRUE(ComputeKvOffsetMaps(clientCfg.keyResolution.engine, clientCfg.modelConfig,
                                    clientCfg.offsetAlignmentBytes, offsetMaps)
                    .ok());

    std::unordered_map<std::uint32_t, std::size_t> valueSizes;
    for (const auto& [gnsid, nsMap] : offsetMaps) { valueSizes.emplace(gnsid, nsMap.valueSizeBytes); }
    // Simulate manually configured SGLang warmup namespace default:4096.
    const std::uint32_t warmupGnsid = HashNamespace("default");
    valueSizes.emplace(warmupGnsid, 4096U);

    ClientTaskManager mgr;
    ASSERT_TRUE(mgr.ConfigureOffsets(clientCfg, valueSizes, &offsetMaps).ok());

    const std::uint32_t kGnsid = HashNamespace("tenant-a_k_pp0");
    const std::uint32_t idxGnsid = HashNamespace("tenant-a_indexer_pp0");

    auto makeEntry = [](std::uint32_t gnsid, std::uint32_t offset, std::uint64_t size) {
        ResolvedKVBuffer entry;
        entry.key.gnsid = gnsid;
        entry.offset = offset;
        entry.buffer.region.size = size;
        return entry;
    };

    // Out-of-order indexer slices + identity main KV slice + warmup default:4096 passthrough.
    std::vector<ResolvedKVBuffer> batch = {
        makeEntry(idxGnsid, 650496U, 8448U),
        makeEntry(idxGnsid, 8448U, 8448U),
        makeEntry(kGnsid, 41984U, 41984U),
        makeEntry(warmupGnsid, 0U, 4096U),
    };
    ASSERT_TRUE(mgr.AlignWithOffsetMap(batch).ok());
    EXPECT_EQ(batch[0].offset, 670208U);
    EXPECT_EQ(batch[1].offset, 8704U);
    EXPECT_EQ(batch[2].offset, 41984U);
    EXPECT_EQ(batch[3].offset, 0U);

    // Strict length == expectedLength enforced even on isIdentity main KV namespace.
    std::vector<ResolvedKVBuffer> shortOnIdentity = {makeEntry(kGnsid, 0U, 40960U)};
    EXPECT_EQ(mgr.AlignWithOffsetMap(shortOnIdentity).code, StatusCode::INVALID_ARGUMENT);

    // Non-zero offset on warmup passthrough or unconfigured gnsid is rejected.
    std::vector<ResolvedKVBuffer> badWarmup = {makeEntry(warmupGnsid, 512U, 4096U)};
    EXPECT_EQ(mgr.AlignWithOffsetMap(badWarmup).code, StatusCode::INVALID_ARGUMENT);

    std::vector<ResolvedKVBuffer> unknownNs = {makeEntry(HashNamespace("unknown-ns"), 0U, 512U)};
    EXPECT_EQ(mgr.AlignWithOffsetMap(unknownNs).code, StatusCode::INVALID_ARGUMENT);
}

TEST(KvOffsetMapTest, ModelSpecLoaderParsesExplicitArchAndOrthogonalEngineCapabilities)
{
    ModelGeometrySpec spec;
    EngineCapabilitySpec engineSpec;

    ASSERT_TRUE(ResolveModelSpec(InferenceEngine::VLLM_ASCEND, MakeGlm52VllmConfig(true), spec,
                                 engineSpec)
                    .ok());
    EXPECT_EQ(spec.arch, "dsa");
    EXPECT_TRUE(engineSpec.supportsLayerwise);
    EXPECT_EQ(engineSpec.indexerActiveLayers, 21U);

    ASSERT_TRUE(
        ResolveModelSpec(InferenceEngine::SGLANG, MakeGlm52SglangConfig(), spec, engineSpec).ok());
    EXPECT_EQ(spec.arch, "dsa");
    EXPECT_TRUE(engineSpec.supportsDirectLinker);
    EXPECT_FALSE(engineSpec.supportsLayerwise);

    KvModelConfig dsv4Bulk;
    dsv4Bulk.name = "deepseek-v4.1-flash";
    dsv4Bulk.vllm.useLayerwise = false;
    ASSERT_TRUE(
        ResolveModelSpec(InferenceEngine::VLLM_ASCEND, dsv4Bulk, spec, engineSpec).ok());
    EXPECT_EQ(spec.arch, "dsv4");
    EXPECT_FALSE(engineSpec.supportsLayerwise);
}

}  // namespace
}  // namespace kv::test
