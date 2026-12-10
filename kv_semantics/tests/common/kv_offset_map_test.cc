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

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "json_utils.h"
#include "key_resolver.h"
#include "kv_offset_map.h"
#include "kv_types.h"
#include "model_spec_loader.h"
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


void ExpectSlices(const NamespaceOffsetMap& map, const std::string& name,
                  const std::vector<std::uint32_t>& lengths)
{
    SCOPED_TRACE(name);
    EXPECT_EQ(map.namespaceName, name);
    EXPECT_EQ(map.gnsid, HashNamespace(name));
    ASSERT_EQ(map.offsetMap.size(), lengths.size());
    std::uint32_t raw = 0;
    std::uint32_t end = 0;
    for (const auto length : lengths) {
        SCOPED_TRACE(raw);
        const std::uint32_t asu = ((end + 511U) / 512U) * 512U;
        const auto entry = map.offsetMap.find(raw);
        ASSERT_NE(entry, map.offsetMap.end());
        EXPECT_EQ(entry->second.expectedLength, length);
        EXPECT_EQ(entry->second.asuOffset, asu);
        raw += length;
        end = asu + length;
    }
    EXPECT_EQ(map.rawTotalBytes, raw);
    EXPECT_EQ(map.valueSizeBytes, end);
}

std::vector<std::uint32_t> GlmVllmSlices(std::uint32_t first, std::uint32_t last,
                                        const std::vector<std::uint32_t>& main,
                                        const std::vector<std::uint32_t>& indexer)
{
    // Official GLM-5.2/5.3 config.json indexer_types, in physical-layer order.
    const std::vector<std::uint32_t> active{0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34,
                                            38, 42, 46, 50, 54, 58, 62, 66, 70, 74};
    std::vector<std::uint32_t> lengths;
    for (auto layer = first; layer < last; ++layer) {
        lengths.insert(lengths.end(), main.begin(), main.end());
        if (std::find(active.begin(), active.end(), layer) != active.end()) {
            lengths.insert(lengths.end(), indexer.begin(), indexer.end());
        }
    }
    return lengths;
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

    ExpectSlices(nsMap, "tenant-a", GlmVllmSlices(0, 78, {83968}, {16384, 256}));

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

    // Layer 3 is the first 'shared' layer (no indexer). Layer 4 main KV begins at raw=385,792.
    EXPECT_EQ(nsMap.offsetMap.at(301824U).asuOffset, 302592U);
    EXPECT_EQ(nsMap.offsetMap.at(301824U).expectedLength, 83968U);
    EXPECT_EQ(nsMap.offsetMap.at(385792U).asuOffset, 386560U);
    EXPECT_EQ(nsMap.offsetMap.at(385792U).expectedLength, 83968U);
    EXPECT_EQ(nsMap.offsetMap.at(469760U).asuOffset, 470528U);
    EXPECT_EQ(nsMap.offsetMap.at(469760U).expectedLength, 83968U);

    // Layer 6 is the next 'full' active indexer layer.
    EXPECT_EQ(nsMap.offsetMap.at(553728U).asuOffset, 554496U);
    EXPECT_EQ(nsMap.offsetMap.at(553728U).expectedLength, 83968U);
    EXPECT_EQ(nsMap.offsetMap.at(637696U).asuOffset, 638464U);
    EXPECT_EQ(nsMap.offsetMap.at(637696U).expectedLength, 16384U);
    EXPECT_EQ(nsMap.offsetMap.at(654080U).asuOffset, 654848U);
    EXPECT_EQ(nsMap.offsetMap.at(654080U).expectedLength, 256U);

    // Last slice (Layer 77 main KV): raw=6,814,976 -> asu=6,820,352 (21 * 256 = +5,376 B).
    EXPECT_EQ(nsMap.offsetMap.at(6814976U).asuOffset, 6820352U);
    EXPECT_EQ(nsMap.offsetMap.at(6814976U).expectedLength, 83968U);

    // PP=2 with explicit 42/36 split: stage 0 has 12 active indexers, stage 1 has 9 active indexers.
    auto ppCfg = MakeGlm52VllmConfig(true);
    ppCfg.ppSize = 2;
    ppCfg.ppLayerCounts = {42, 36};
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, ppCfg, kAlignmentBytes,
                                    mapsByGnsid, &ordered)
                    .ok());
    ASSERT_EQ(ordered.size(), 2U);
    EXPECT_EQ(ordered[0].namespaceName, "tenant-a_pp0");
    EXPECT_EQ(ordered[0].valueSizeBytes, 3729408U);
    EXPECT_EQ(ordered[1].namespaceName, "tenant-a_pp1");
    EXPECT_EQ(ordered[1].valueSizeBytes, 3174912U);

    // Default vLLM PP=4 partition (vllm/distributed/utils.py::get_pp_indices): [19, 20, 20, 19].
    // Active indexers per stage: pp0=[0,1,2,6,10,14,18] (7, ends with active L18 scale unpadded),
    // pp1=[22,26,30,34,38] (5, ends with active L38 scale unpadded),
    // pp2=[42,46,50,54,58] (5, ends with active L58 scale unpadded),
    // pp3=[62,66,70,74] (4, ends with shared L77).
    auto pp4Cfg = MakeGlm52VllmConfig(true);
    pp4Cfg.ppSize = 4;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, pp4Cfg, kAlignmentBytes,
                                    mapsByGnsid, &ordered)
                    .ok());
    ASSERT_EQ(ordered.size(), 4U);
    EXPECT_EQ(ordered[0].namespaceName, "tenant-a_pp0");
    EXPECT_EQ(ordered[0].offsetMap.size(), 19U + 7U * 2U);
    EXPECT_EQ(ordered[0].valueSizeBytes, 19U * 83968U + 6U * (16384U + 512U) + 16384U + 256U);
    EXPECT_EQ(ordered[1].namespaceName, "tenant-a_pp1");
    EXPECT_EQ(ordered[1].offsetMap.size(), 20U + 5U * 2U);
    EXPECT_EQ(ordered[1].valueSizeBytes, 20U * 83968U + 4U * (16384U + 512U) + 16384U + 256U);
    EXPECT_EQ(ordered[2].namespaceName, "tenant-a_pp2");
    EXPECT_EQ(ordered[2].offsetMap.size(), 20U + 5U * 2U);
    EXPECT_EQ(ordered[2].valueSizeBytes, 20U * 83968U + 4U * (16384U + 512U) + 16384U + 256U);
    EXPECT_EQ(ordered[3].namespaceName, "tenant-a_pp3");
    EXPECT_EQ(ordered[3].offsetMap.size(), 19U + 4U * 2U);
    const std::uint32_t stageBounds[] = {0, 19, 39, 59, 78};
    for (std::uint32_t stage = 0; stage < 4; ++stage) {
        ExpectSlices(ordered[stage], "tenant-a_pp" + std::to_string(stage),
                     GlmVllmSlices(stageBounds[stage], stageBounds[stage + 1], {83968}, {16384, 256}));
    }
    EXPECT_EQ(ordered[3].valueSizeBytes, 19U * 83968U + 4U * (16384U + 512U));
}

TEST(KvOffsetMapTest, Glm52VllmAscendBf16DtypesAndMtp)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    std::vector<NamespaceOffsetMap> ordered;

    // BF16 main KV with explicit int8 indexer: two main slices (131,072 + 16,384) + int8 indexer.
    auto bf16Cfg = MakeGlm52VllmConfig(true);
    bf16Cfg.kvDtype = "bf16";
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, bf16Cfg, kAlignmentBytes,
                                    mapsByGnsid, &ordered)
                    .ok());
    ASSERT_EQ(ordered.size(), 1U);
    EXPECT_EQ(ordered[0].offsetMap.size(), 198U);  // 78*2 + 21*2
    EXPECT_EQ(ordered[0].offsetMap.at(0U).expectedLength, 131072U);
    EXPECT_EQ(ordered[0].offsetMap.at(131072U).expectedLength, 16384U);
    EXPECT_EQ(ordered[0].offsetMap.at(147456U).expectedLength, 16384U);
    EXPECT_EQ(ordered[0].offsetMap.at(163840U).expectedLength, 256U);

    // BF16 main KV with omitted indexer_dtype defaults to BF16 indexer (32,768 B, no scale),
    // matching vllm-ascend v0.30.0 unquantized GLM-5.2/5.3 default.
    auto bf16DefaultIdx = bf16Cfg;
    bf16DefaultIdx.indexerDtype.clear();
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, bf16DefaultIdx, kAlignmentBytes,
                                    mapsByGnsid, &ordered)
                    .ok());
    EXPECT_EQ(ordered[0].offsetMap.size(), 177U);  // 78*2 + 21*1
    EXPECT_EQ(ordered[0].offsetMap.at(147456U).expectedLength, 32768U);
    EXPECT_EQ(ordered[0].valueSizeBytes, 12189696U);
    EXPECT_TRUE(ordered[0].isIdentity);

    // Production int8 alias + fp8 indexer (4 B/tok FP32 scale -> 512 B/slice, all 512B-aligned).
    auto int8Fp8Cfg = MakeGlm52VllmConfig(true);
    int8Fp8Cfg.kvDtype = "int8";
    int8Fp8Cfg.indexerDtype = "fp8";
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, int8Fp8Cfg, kAlignmentBytes,
                                    mapsByGnsid, &ordered)
                    .ok());
    EXPECT_TRUE(ordered[0].isIdentity);
    EXPECT_EQ(ordered[0].offsetMap.at(100352U).expectedLength, 512U);

    // MTP layer (1 extra layer with active indexer) at PP=1 -> tenant-a (vllm-ascend v0.30.0).
    auto mtpCfg = MakeGlm52VllmConfig(true);
    mtpCfg.vllm.mtpLayers = 1;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, mtpCfg, kAlignmentBytes,
                                    mapsByGnsid, &ordered)
                    .ok());
    ASSERT_EQ(ordered.size(), 1U);
    EXPECT_EQ(ordered[0].namespaceName, "tenant-a");
    EXPECT_EQ(ordered[0].offsetMap.size(), 123U);
    EXPECT_EQ(ordered[0].valueSizeBytes, 7004928U);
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

    // layerwise_max_transfer_bytes is invalid on bulk mode.
    auto badBulk = MakeGlm52VllmConfig(false);
    badBulk.vllm.layerwiseMaxTransferBytes = 65536U;
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badBulk, kAlignmentBytes, mapsByGnsid)
            .code,
        StatusCode::INVALID_ARGUMENT);
}

TEST(KvOffsetMapTest, Glm52VllmAscendBulkCoalescedBf16MatchesOfficialSegments)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    std::vector<NamespaceOffsetMap> ordered;

    // Mirrors vllm-ascend v0.30.0 tests/ut/distributed/ascend_store/
    // test_coalesced_cache_transfer.py (scale=3 -> block_size=384, NoPE=512, RoPE=64, BF16):
    // 1) Coalesced without inter-page gap: Layer 0 main KV is 1 slice [442,368].
    auto coalescedContig = MakeGlm52VllmConfig(false);
    coalescedContig.blockSize = 384;
    coalescedContig.kvDtype = "bf16";
    coalescedContig.vllm.bulkCoalescedMainKv = true;
    coalescedContig.vllm.mainKvStrideSplit = false;
    auto status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, coalescedContig,
                                      kAlignmentBytes, mapsByGnsid, &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(ordered.size(), 1U);
    EXPECT_EQ(ordered[0].namespaceName, "tenant-a_group0_pp0");
    EXPECT_EQ(ordered[0].offsetMap.size(), 78U + 21U * 2U);
    ExpectSlices(ordered[0], "tenant-a_group0_pp0",
                 GlmVllmSlices(0, 78, {442368}, {49152, 768}));
    const auto contiguousSize = ordered[0].valueSizeBytes;
    EXPECT_EQ(ordered[0].offsetMap.at(0U).expectedLength, 442368U);
    EXPECT_EQ(ordered[0].offsetMap.at(442368U).expectedLength, 49152U);   // L0 indexer K (384*128)
    EXPECT_EQ(ordered[0].offsetMap.at(491520U).expectedLength, 768U);     // L0 indexer scale (384*2)

    // 2) Coalesced with inter-page gap: Layer 0 main KV is 3 slices [147,456, 147,456, 147,456].
    auto coalescedPaged = coalescedContig;
    coalescedPaged.vllm.mainKvStrideSplit = true;
    status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, coalescedPaged, kAlignmentBytes,
                                 mapsByGnsid, &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(ordered.size(), 1U);
    EXPECT_EQ(ordered[0].offsetMap.size(), 78U * 3U + 21U * 2U);
    ExpectSlices(ordered[0], "tenant-a_group0_pp0",
                 GlmVllmSlices(0, 78, {147456, 147456, 147456}, {49152, 768}));
    EXPECT_EQ(ordered[0].valueSizeBytes, contiguousSize);
    EXPECT_EQ(ordered[0].offsetMap.at(0U).expectedLength, 147456U);
    EXPECT_EQ(ordered[0].offsetMap.at(147456U).expectedLength, 147456U);
    EXPECT_EQ(ordered[0].offsetMap.at(294912U).expectedLength, 147456U);
    EXPECT_EQ(ordered[0].offsetMap.at(442368U).expectedLength, 49152U);

    // 3) Separate-storage bulk (bulk_coalesced_main_kv=false): Layer 0 main KV is [393,216, 49,152].
    auto separateBulk = coalescedContig;
    separateBulk.vllm.bulkCoalescedMainKv = false;
    status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, separateBulk, kAlignmentBytes,
                                 mapsByGnsid, &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(ordered[0].offsetMap.at(0U).expectedLength, 393216U);
    EXPECT_EQ(ordered[0].offsetMap.at(393216U).expectedLength, 49152U);

    // 4) Guardrails: rejected on layerwise, scale==1 (block_size=128), and single-tensor c8.
    auto badLayerwise = coalescedContig;
    badLayerwise.vllm.useLayerwise = true;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badLayerwise, kAlignmentBytes,
                                  mapsByGnsid)
                  .code,
              StatusCode::INVALID_ARGUMENT);

    auto badScale1 = coalescedContig;
    badScale1.blockSize = 128;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badScale1, kAlignmentBytes,
                                  mapsByGnsid)
                  .code,
              StatusCode::INVALID_ARGUMENT);

    auto badC8 = coalescedContig;
    badC8.kvDtype = "c8";
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badC8, kAlignmentBytes, mapsByGnsid).code,
        StatusCode::INVALID_ARGUMENT);
}

TEST(KvOffsetMapTest, Glm52SglangDirectLinkerFlashMlaTrtllmAndStrictValidation)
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

    // The pinned tag's actual CLI backend spellings and buffer geometry.
    for (const auto* backend : {"flashmla_kv", "trtllm", "tilelang"}) {
        cfg.sglang.attnBackend = backend;
        status = ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, kAlignmentBytes, mapsByGnsid,
                                     &ordered);
        ASSERT_TRUE(status.ok()) << status.message;
        ASSERT_EQ(ordered.size(), 2U);
        const std::uint32_t mainBytes = cfg.sglang.attnBackend == "flashmla_kv" ? 41984U : 36864U;
        ExpectSlices(ordered[0], "tenant-a_k_pp0", std::vector<std::uint32_t>(78, mainBytes));
        ExpectSlices(ordered[1], "tenant-a_indexer_pp0", std::vector<std::uint32_t>(78, 8448));
    }
    cfg.sglang.attnBackend = "prims_ts";
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, kAlignmentBytes, mapsByGnsid).code,
              StatusCode::UNSUPPORTED);
    cfg.sglang.attnBackend = "trtllm";

    // sglang v0.5.23 IndexKeyCache for GLM DSA does not support FP4 indexer (132 B/tok only).
    auto badFp4Idx = cfg;
    badFp4Idx.indexerDtype = "fp4";
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, badFp4Idx, kAlignmentBytes, mapsByGnsid)
                  .code,
              StatusCode::UNSUPPORTED);

    // sglang v0.5.23 CUDA DSA physical page size must be 64 (rejects vLLM's 128).
    auto badBlockSize = MakeGlm52SglangConfig();
    badBlockSize.blockSize = 128;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, badBlockSize, kAlignmentBytes,
                                  mapsByGnsid)
                  .code,
              StatusCode::INVALID_ARGUMENT);

    // SGLang PP=4 remainder-to-back partition: [19, 19, 20, 20] layers across pp0..pp3.
    auto ppCfg = MakeGlm52SglangConfig();
    ppCfg.ppSize = 4;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::SGLANG, ppCfg, kAlignmentBytes, mapsByGnsid,
                                    &ordered)
                    .ok());
    ASSERT_EQ(ordered.size(), 8U);
    EXPECT_EQ(ordered[0].namespaceName, "tenant-a_k_pp0");
    EXPECT_EQ(ordered[0].offsetMap.size(), 19U);
    EXPECT_EQ(ordered[2].namespaceName, "tenant-a_k_pp1");
    EXPECT_EQ(ordered[2].offsetMap.size(), 19U);
    EXPECT_EQ(ordered[4].namespaceName, "tenant-a_k_pp2");
    EXPECT_EQ(ordered[4].offsetMap.size(), 20U);
    EXPECT_EQ(ordered[6].namespaceName, "tenant-a_k_pp3");
    EXPECT_EQ(ordered[6].offsetMap.size(), 20U);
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

    std::vector<std::uint32_t> main(78, 41984);
    main.push_back(73728);
    ExpectSlices(ordered[0], "tenant-a_k_pp0", main);
    ExpectSlices(ordered[1], "tenant-a_indexer_pp0", std::vector<std::uint32_t>(79, 8448));

    cfg.sglang.draftLayers = 2;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, cfg, kAlignmentBytes, mapsByGnsid).code,
              StatusCode::INVALID_ARGUMENT);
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

    ExpectSlices(ordered[0], "tenant-a", GlmVllmSlices(0, 78, {83968}, {16384, 256}));

    auto sglangCfg = MakeGlm52SglangConfig();
    sglangCfg.name = "glm-5.3";
    status = ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, kAlignmentBytes, mapsByGnsid,
                                 &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(ordered[0].valueSizeBytes, 3274752U);
    EXPECT_EQ(ordered[1].valueSizeBytes, 678656U);
    ExpectSlices(ordered[0], "tenant-a_k_pp0", std::vector<std::uint32_t>(78, 41984));
    ExpectSlices(ordered[1], "tenant-a_indexer_pp0", std::vector<std::uint32_t>(78, 8448));
}

TEST(KvOffsetMapTest, DeepSeekV41FlashVllmAscendAndSglangExactLayouts)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    std::vector<NamespaceOffsetMap> ordered;

    // 1) vLLM-Ascend layerwise is explicitly unsupported for DeepSeek-V4.1-Flash (v0.30.0 CED
    //    hybrid attention requires use_layerwise=false).
    KvModelConfig vllmLayerwise;
    vllmLayerwise.name = "deepseek-v4.1-flash";
    vllmLayerwise.baseKvns = "tenant-a";
    vllmLayerwise.blockSize = 128;
    vllmLayerwise.kvDtype = "bf16";
    vllmLayerwise.vllm.useLayerwise = true;
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmLayerwise, kAlignmentBytes,
                            mapsByGnsid)
            .code,
        StatusCode::UNSUPPORTED);

    // 2) vLLM-Ascend A2/A3 bulk (use_layerwise=false, block_size=128):
    //    group0 (4 source layers [2,8,14,20], lexicographical order [idxK, idxScale, longKv]) +
    //    10 target SWA groups (group2..group11, skipping non-cacheable CircularBuffer group1).
    KvModelConfig vllmBulk = vllmLayerwise;
    vllmBulk.vllm.useLayerwise = false;
    vllmBulk.vllm.hardwareProfile = "a2_a3";
    auto status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmBulk, kAlignmentBytes,
                                      mapsByGnsid, &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(ordered.size(), 11U);
    EXPECT_EQ(ordered[0].namespaceName, "tenant-a_group0_pp0");
    EXPECT_EQ(ordered[0].offsetMap.size(), 12U);
    ExpectSlices(ordered[0], "tenant-a_group0_pp0",
                 {8192, 128, 65536, 8192, 128, 65536, 8192, 128, 65536, 16384, 256, 131072});
    for (std::uint32_t group = 2; group <= 11; ++group) {
        ExpectSlices(ordered[group - 1], "tenant-a_group" + std::to_string(group) + "_pp0",
                     {131072, 131072, 131072, 131072});
    }
    // L2 (ratio=2 -> 64 rows): idxK=8192, idxScale=128 (+384 pad), longKv=65536.
    EXPECT_EQ(ordered[0].offsetMap.at(0U).expectedLength, 8192U);
    EXPECT_EQ(ordered[0].offsetMap.at(8192U).expectedLength, 128U);
    EXPECT_EQ(ordered[0].offsetMap.at(8320U).asuOffset, 8704U);
    EXPECT_EQ(ordered[0].offsetMap.at(8320U).expectedLength, 65536U);
    EXPECT_EQ(ordered[0].valueSizeBytes, 370688U);
    EXPECT_EQ(ordered[1].namespaceName, "tenant-a_group2_pp0");
    EXPECT_EQ(ordered[1].offsetMap.size(), 4U);
    EXPECT_EQ(ordered[1].valueSizeBytes, 4U * 131072U);
    EXPECT_EQ(ordered[10].namespaceName, "tenant-a_group11_pp0");

    // 3) vLLM-Ascend A5 bulk + 3 DSpark draft SWA layers (group12):
    //    group0 has 13 slices including L20 k_cache_folded (8,704 B) before L20 long_kv (40,960 B).
    KvModelConfig vllmA5 = vllmBulk;
    vllmA5.vllm.hardwareProfile = "a5";
    vllmA5.vllm.mtpLayers = 3;
    status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmA5, kAlignmentBytes,
                                 mapsByGnsid, &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(ordered.size(), 12U);
    EXPECT_EQ(ordered[0].namespaceName, "tenant-a_group0_pp0");
    EXPECT_EQ(ordered[0].offsetMap.size(), 13U);
    EXPECT_EQ(ordered[0].valueSizeBytes, 133632U);
    ExpectSlices(ordered[0], "tenant-a_group0_pp0",
                 {4096, 256, 20480, 4096, 256, 20480, 4096, 256, 20480, 8192, 512, 8704, 40960});
    for (std::uint32_t group = 2; group <= 11; ++group) {
        ExpectSlices(ordered[group - 1], "tenant-a_group" + std::to_string(group) + "_pp0",
                     {69632, 69632, 69632, 69632});
    }
    ExpectSlices(ordered[11], "tenant-a_group12_pp0", {69632, 69632, 69632});
    // L20 starts after 3 * (4096 + 256 + 20480) = 74,496 raw bytes:
    // idxK=8192, idxScale=512, k_cache_folded=8704, longKv=40960.
    EXPECT_EQ(ordered[0].offsetMap.at(74496U).expectedLength, 8192U);
    EXPECT_EQ(ordered[0].offsetMap.at(82688U).expectedLength, 512U);
    EXPECT_EQ(ordered[0].offsetMap.at(83200U).expectedLength, 8704U);
    EXPECT_EQ(ordered[0].offsetMap.at(91904U).expectedLength, 40960U);
    EXPECT_EQ(ordered[11].namespaceName, "tenant-a_group12_pp0");
    EXPECT_EQ(ordered[11].offsetMap.size(), 3U);
    EXPECT_EQ(ordered[11].valueSizeBytes, 3U * 69632U);

    // 4) vLLM-Ascend v0.30.0 deepseek-v4.1-flash only supports PP=1; PP>1 is rejected.
    KvModelConfig vllmPp2 = vllmBulk;
    vllmPp2.ppSize = 2;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmPp2, kAlignmentBytes,
                                  mapsByGnsid)
                  .code,
              StatusCode::UNSUPPORTED);

    // 5) SGLang Direct Linker (GPU page_size=256): bare fp8/fp8_e4m3 + flashmla is rejected
    //    because runtime GPU/env selects between V4 (149,760 B) and V41/V41_FP4 (73,728 B).
    KvModelConfig sglangCfg;
    sglangCfg.name = "deepseek-v4.1-flash";
    sglangCfg.baseKvns = "tenant-a";
    sglangCfg.blockSize = 256;
    sglangCfg.kvDtype = "fp8_e4m3";
    sglangCfg.sglang.useDirectLinker = true;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, kAlignmentBytes, mapsByGnsid)
                  .code,
              StatusCode::INVALID_ARGUMENT);

    // Explicit KVLayout.V4: C1=1 layer ([20]), C2=3 layers ([2,8,14], 128 slots), SWA=40 layers,
    // FP4 forced indexer.
    sglangCfg.kvDtype = "v4";
    status = ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, kAlignmentBytes, mapsByGnsid,
                                 &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(ordered.size(), 5U);
    EXPECT_EQ(ordered[0].namespaceName, "tenant-a_deepseek_v4_c1_pp0");
    EXPECT_EQ(ordered[0].offsetMap.size(), 1U);
    EXPECT_EQ(ordered[0].valueSizeBytes, 149760U);
    EXPECT_EQ(ordered[1].namespaceName, "tenant-a_deepseek_v4_c1_indexer_pp0");
    EXPECT_EQ(ordered[1].offsetMap.size(), 1U);
    EXPECT_EQ(ordered[1].valueSizeBytes, 17408U);
    EXPECT_EQ(ordered[2].namespaceName, "tenant-a_deepseek_v4_c2_pp0");
    EXPECT_EQ(ordered[2].offsetMap.size(), 3U);
    EXPECT_EQ(ordered[2].valueSizeBytes, 225408U);
    EXPECT_EQ(ordered[3].namespaceName, "tenant-a_deepseek_v4_c2_indexer_pp0");
    EXPECT_EQ(ordered[3].offsetMap.size(), 3U);
    EXPECT_EQ(ordered[3].valueSizeBytes, 26112U);
    EXPECT_EQ(ordered[4].namespaceName, "tenant-a_swa_pp0");
    EXPECT_EQ(ordered[4].offsetMap.size(), 40U);
    EXPECT_EQ(ordered[4].valueSizeBytes, 6000384U);

    ExpectSlices(ordered[0], "tenant-a_deepseek_v4_c1_pp0", {149760});
    ExpectSlices(ordered[1], "tenant-a_deepseek_v4_c1_indexer_pp0", {17408});
    ExpectSlices(ordered[2], "tenant-a_deepseek_v4_c2_pp0", {74880, 74880, 74880});
    ExpectSlices(ordered[3], "tenant-a_deepseek_v4_c2_indexer_pp0", {8704, 8704, 8704});
    ExpectSlices(ordered[4], "tenant-a_swa_pp0", std::vector<std::uint32_t>(40, 149760));

    // 6) SGLang V41 / V41_FP4 / V41_FP4_NEW / V41_FP8:
    //    Main SWA pool is ALWAYS V41/V41_NEW (528 B/tok -> 40 * 135,168 = 5,406,720 B);
    //    never shrunk to FP4 (288 B/tok) even when kv_dtype=v41_fp4/v41_fp4_new.
    for (const char* fp4CompressedDtype : {"v41", "v41_new", "v41_fp4", "v41_fp4_new"}) {
        sglangCfg.kvDtype = fp4CompressedDtype;
        sglangCfg.sglang.swaBoundedReplay = false;
        ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, kAlignmentBytes,
                                        mapsByGnsid, &ordered)
                        .ok())
            << fp4CompressedDtype;
        ASSERT_EQ(ordered.size(), 5U) << fp4CompressedDtype;
        ExpectSlices(ordered[0], "tenant-a_deepseek_v4_c1_pp0", {73728});
        ExpectSlices(ordered[1], "tenant-a_deepseek_v4_c1_indexer_pp0", {17408});
        ExpectSlices(ordered[2], "tenant-a_deepseek_v4_c2_pp0", {36864, 36864, 36864});
        ExpectSlices(ordered[3], "tenant-a_deepseek_v4_c2_indexer_pp0", {8704, 8704, 8704});
        ExpectSlices(ordered[4], "tenant-a_swa_pp0", std::vector<std::uint32_t>(40, 135168));
        EXPECT_EQ(ordered[0].valueSizeBytes, 73728U) << fp4CompressedDtype;       // C1 (256 * 288)
        EXPECT_EQ(ordered[2].valueSizeBytes, 3U * 36864U) << fp4CompressedDtype;  // C2 (128 * 288)
        EXPECT_EQ(ordered[4].namespaceName, "tenant-a_swa_pp0") << fp4CompressedDtype;
        EXPECT_EQ(ordered[4].valueSizeBytes, 40U * 135168U) << fp4CompressedDtype;  // 5,406,720 B
    }

    sglangCfg.kvDtype = "v41";
    sglangCfg.sglang.swaBoundedReplay = true;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, kAlignmentBytes,
                                    mapsByGnsid, &ordered)
                    .ok());
    ASSERT_EQ(ordered.size(), 4U);
    EXPECT_EQ(ordered[0].valueSizeBytes, 73728U);       // V41_FP4 C1 (256 slots)
    EXPECT_EQ(ordered[2].valueSizeBytes, 3U * 36864U);  // V41_FP4 C2 (128 slots)

    sglangCfg.kvDtype = "v41_fp8";
    sglangCfg.sglang.swaBoundedReplay = false;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, kAlignmentBytes,
                                    mapsByGnsid, &ordered)
                    .ok());
    ASSERT_EQ(ordered.size(), 5U);
    EXPECT_EQ(ordered[0].valueSizeBytes, 135168U);      // V41 FP8 C1 (256 * 528 = 135,168)
    EXPECT_EQ(ordered[2].valueSizeBytes, 3U * 67584U);  // V41 FP8 C2 (128 * 528 = 67,584)
    EXPECT_EQ(ordered[4].valueSizeBytes, 40U * 135168U);  // V41 FP8 SWA (5,406,720 B)

    // 7) SGLang DSV4.1 attn_backend x kv_dtype cross-validation (sglang v0.5.23 L206-210):
    //    - trtllm accepts ONLY uniform_fp8 / fp8 / fp8_e4m3 (512 B/tok) and rejects v4 / v41*.
    //    - flashmla rejects uniform_fp8; flashmla_mega rejects v4; unknown backend is rejected.
    for (const char* trtllmOkDtype : {"uniform_fp8", "fp8", "fp8_e4m3"}) {
        auto trtCfg = sglangCfg;
        trtCfg.sglang.attnBackend = "trtllm";
        trtCfg.kvDtype = trtllmOkDtype;
        ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::SGLANG, trtCfg, kAlignmentBytes,
                                        mapsByGnsid, &ordered)
                        .ok())
            << trtllmOkDtype;
        ASSERT_EQ(ordered.size(), 5U) << trtllmOkDtype;
        EXPECT_EQ(ordered[0].valueSizeBytes, 256U * 512U) << trtllmOkDtype;        // 131,072 B
        EXPECT_EQ(ordered[2].valueSizeBytes, 3U * 128U * 512U) << trtllmOkDtype;   // 196,608 B
        EXPECT_EQ(ordered[4].valueSizeBytes, 40U * 256U * 512U) << trtllmOkDtype;  // 5,242,880 B
    }
    for (const char* trtllmBadDtype :
         {"v4", "v41", "v41_new", "v41_fp8", "v41_fp8_new", "v41_fp4", "v41_fp4_new"}) {
        auto trtBad = sglangCfg;
        trtBad.sglang.attnBackend = "trtllm";
        trtBad.kvDtype = trtllmBadDtype;
        EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, trtBad, kAlignmentBytes, mapsByGnsid)
                      .code,
                  StatusCode::UNSUPPORTED)
            << trtllmBadDtype;
    }

    auto flashmlaUniform = sglangCfg;
    flashmlaUniform.sglang.attnBackend = "flashmla";
    flashmlaUniform.kvDtype = "uniform_fp8";
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::SGLANG, flashmlaUniform, kAlignmentBytes, mapsByGnsid)
            .code,
        StatusCode::UNSUPPORTED);

    auto megaV4 = sglangCfg;
    megaV4.sglang.attnBackend = "flashmla_mega";
    megaV4.kvDtype = "v4";
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, megaV4, kAlignmentBytes, mapsByGnsid)
                  .code,
              StatusCode::UNSUPPORTED);

    auto unknownBackend = sglangCfg;
    unknownBackend.sglang.attnBackend = "tilelang";
    unknownBackend.kvDtype = "v41";
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::SGLANG, unknownBackend, kAlignmentBytes, mapsByGnsid)
            .code,
        StatusCode::UNSUPPORTED);

    // 8) SGLang CUDA DSV4.1 enforces page_size=256, fp4-only low-ratio indexers, and rejects
    //    unsupported NPU/BF16 dtypes & PP>1.
    auto hipBackend = sglangCfg;
    hipBackend.sglang.attnBackend = "aiter_sparse";
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, hipBackend, kAlignmentBytes, mapsByGnsid)
                  .code,
              StatusCode::UNSUPPORTED);

    auto badCudaPage = sglangCfg;
    badCudaPage.blockSize = 128;
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::SGLANG, badCudaPage, kAlignmentBytes, mapsByGnsid)
            .code,
        StatusCode::INVALID_ARGUMENT);

    auto badIdxDtype = sglangCfg;
    badIdxDtype.indexerDtype = "fp8";
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::SGLANG, badIdxDtype, kAlignmentBytes, mapsByGnsid)
            .code,
        StatusCode::UNSUPPORTED);

    auto badNpuDtype = sglangCfg;
    badNpuDtype.kvDtype = "npu_a5";
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::SGLANG, badNpuDtype, kAlignmentBytes, mapsByGnsid)
            .code,
        StatusCode::UNSUPPORTED);

    sglangCfg.ppSize = 2;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, kAlignmentBytes, mapsByGnsid)
                  .code,
              StatusCode::UNSUPPORTED);
}

TEST(KvOffsetMapTest, BuildOffsetMapsRejectsZeroLengthOverflowAndDuplicateNamespace)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;

    // Zero-length slice rejected.
    EXPECT_EQ(BuildOffsetMaps({{"ns-a", {1024, 0, 1024}}}, 512, maps).code,
              StatusCode::INVALID_ARGUMENT);

    // 24-bit wire slice length limit (0xFFFFFF = 16,777,215 B) accepted; +1 B rejected.
    EXPECT_TRUE(BuildOffsetMaps({{"ns-max24", {0xFFFFFFULL}}}, 512, maps).ok());
    EXPECT_EQ(BuildOffsetMaps({{"ns-over24", {0x1000000ULL}}}, 512, maps).code,
              StatusCode::INVALID_ARGUMENT);

    // Uint32 protocol total-offset overflow caught safely via uint64 accumulation using legal
    // <= 0xFFFFFF slices (257 * 0xFFF000 > UINT32_MAX).
    const std::vector<std::uint64_t> manyLegalSlices(257U, 0xFFF000ULL);
    EXPECT_EQ(BuildOffsetMaps({{"ns-big", manyLegalSlices}}, 512, maps).code,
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

    // Valid partitioned config parses cleanly (including bulk_coalesced_main_kv).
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
             << "model.vllm.use_layerwise=true\n"
             << "model.vllm.bulk_coalesced_main_kv=false\n"
             << "model.vllm.mamba_cache_dtype=float32\n"
             << "model.vllm.num_speculative_tokens=2\n";
    }
    ASSERT_TRUE(KvClientConfig::LoadFromFile(path, cfg).ok());
    EXPECT_TRUE(cfg.modelConfig.Enabled());
    EXPECT_EQ(cfg.modelConfig.name, "glm-5.2");
    EXPECT_FALSE(cfg.modelConfig.vllm.bulkCoalescedMainKv);
    EXPECT_EQ(cfg.modelConfig.vllm.mambaCacheDtype, "float32");
    EXPECT_EQ(cfg.modelConfig.vllm.numSpeculativeTokens, 2U);
    ASSERT_EQ(cfg.modelConfig.ppLayerCounts.size(), 2U);
    EXPECT_EQ(cfg.modelConfig.ppLayerCounts[0], 40U);
    EXPECT_EQ(cfg.modelConfig.ppLayerCounts[1], 38U);

    // CLI loader parses client.namespace_value_sizes and shares InitModelOffsetMaps conflict check:
    // conflicting manual warmup override (tenant-a:8192) is rejected identically by CLI & Init.
    {
        std::ofstream file(path);
        file << "inference.engine=sglang\n"
             << "client.offset_alignment=512\n"
             << "client.namespace_value_sizes=tenant-a:8192\n"
             << "model.name=glm-5.2\n"
             << "model.base_kvns=tenant-a\n"
             << "model.block_size=64\n"
             << "model.kv_dtype=fp8_e4m3\n";
    }
    KvClientConfig cliCfg;
    std::vector<std::string> manualOrder;
    ASSERT_TRUE(LoadModelLayoutInputFromFile(path, cliCfg, &manualOrder).ok());
    ASSERT_EQ(manualOrder.size(), 1U);
    EXPECT_EQ(manualOrder[0], "tenant-a");
    EXPECT_EQ(cliCfg.namespaceValueSizes.at("tenant-a"), 8192U);

    std::unordered_map<std::uint32_t, std::size_t> cliValueSizes;
    cliValueSizes.emplace(HashNamespace("tenant-a"), cliCfg.namespaceValueSizes.at("tenant-a"));
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> cliMaps;
    std::vector<std::pair<std::string, std::size_t>> orderedValueSizes;
    EXPECT_EQ(InitModelOffsetMaps(cliCfg, cliValueSizes, cliMaps, "", &orderedValueSizes).code,
              StatusCode::INVALID_ARGUMENT);

    // Matching manual warmup + extra custom namespace succeeds identically in CLI & Init.
    {
        std::ofstream file(path);
        file << "inference.engine=sglang\n"
             << "client.offset_alignment=512\n"
             << "client.namespace_value_sizes=tenant-a:4096,extra-ns:16384\n"
             << "model.name=glm-5.2\n"
             << "model.base_kvns=tenant-a\n"
             << "model.block_size=64\n"
             << "model.kv_dtype=fp8_e4m3\n";
    }
    ASSERT_TRUE(LoadModelLayoutInputFromFile(path, cliCfg, &manualOrder).ok());
    cliValueSizes.clear();
    for (const auto& ns : manualOrder) {
        cliValueSizes.emplace(HashNamespace(ns), cliCfg.namespaceValueSizes.at(ns));
    }
    ASSERT_TRUE(
        InitModelOffsetMaps(cliCfg, cliValueSizes, cliMaps, "", &orderedValueSizes).ok());
    ASSERT_EQ(orderedValueSizes.size(), 3U);
    EXPECT_EQ(orderedValueSizes[0].first, "tenant-a_k_pp0");
    EXPECT_EQ(orderedValueSizes[1].first, "tenant-a_indexer_pp0");
    EXPECT_EQ(orderedValueSizes[2].first, "tenant-a");
    EXPECT_EQ(orderedValueSizes[2].second, 4096U);
    EXPECT_EQ(cliValueSizes.at(HashNamespace("extra-ns")), 16384U);

    std::remove(path.c_str());
}

TEST(KvOffsetMapTest, HotPathAlignWithOffsetMapSupportsOutOfOrderStrictLengthAndWarmupPassthrough)
{
    KvClientConfig clientCfg;
    clientCfg.keyResolution.engine = InferenceEngine::SGLANG;
    clientCfg.offsetAlignmentBytes = kAlignmentBytes;
    clientCfg.modelConfig = MakeGlm52SglangConfig();

    std::unordered_map<std::uint32_t, std::size_t> valueSizes;
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> offsetMaps;
    // InitModelOffsetMaps computes maps, populates valueSizes, and auto-registers SGLang's
    // 4096-byte baseKvns warmup passthrough.
    ASSERT_TRUE(InitModelOffsetMaps(clientCfg, valueSizes, offsetMaps).ok());
    const std::uint32_t warmupGnsid = HashNamespace("tenant-a");
    ASSERT_EQ(valueSizes.count(warmupGnsid), 1U);
    EXPECT_EQ(valueSizes.at(warmupGnsid), 4096U);

    // Conflicting pre-configured model or SGLang warmup namespace_value_sizes is rejected.
    std::unordered_map<std::uint32_t, std::size_t> badValueSizes;
    badValueSizes.emplace(HashNamespace("tenant-a_k_pp0"), 12345U);
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> ignoredMaps;
    EXPECT_EQ(InitModelOffsetMaps(clientCfg, badValueSizes, ignoredMaps).code,
              StatusCode::INVALID_ARGUMENT);

    std::unordered_map<std::uint32_t, std::size_t> badWarmupConfig;
    badWarmupConfig.emplace(HashNamespace("tenant-a"), 8192U);
    EXPECT_EQ(InitModelOffsetMaps(clientCfg, badWarmupConfig, ignoredMaps).code,
              StatusCode::INVALID_ARGUMENT);

    ClientTaskManager mgr;
    ASSERT_TRUE(mgr.ConfigureOffsets(clientCfg, valueSizes, std::move(offsetMaps)).ok());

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

    // Non-zero offset or > 24-bit length on warmup passthrough is rejected.
    std::vector<ResolvedKVBuffer> badWarmup = {makeEntry(warmupGnsid, 512U, 4096U)};
    EXPECT_EQ(mgr.AlignWithOffsetMap(badWarmup).code, StatusCode::INVALID_ARGUMENT);

    const std::uint32_t hugeWarmupGnsid = HashNamespace("huge-warmup");
    valueSizes.emplace(hugeWarmupGnsid, 0x1000000U);
    std::vector<ResolvedKVBuffer> over24Warmup = {makeEntry(hugeWarmupGnsid, 0U, 0x1000000U)};
    EXPECT_EQ(mgr.AlignWithOffsetMap(over24Warmup).code, StatusCode::INVALID_ARGUMENT);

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
    EXPECT_EQ(spec.numNextnPredictLayers, 1U);
    EXPECT_TRUE(engineSpec.supportsLayerwise);
    ASSERT_EQ(engineSpec.indexerLayerIndices.size(), 21U);
    EXPECT_EQ(engineSpec.indexerLayerIndices[0], 0U);
    EXPECT_EQ(engineSpec.indexerLayerIndices[3], 6U);
    EXPECT_EQ(engineSpec.indexerLayerIndices[20], 74U);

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
    EXPECT_EQ(spec.numHiddenLayers, 40U);
    EXPECT_EQ(spec.numNextnPredictLayers, 3U);
    ASSERT_TRUE(std::holds_alternative<Dsv4GeometrySpec>(spec.geometry));
    const auto& dsv4Geom = std::get<Dsv4GeometrySpec>(spec.geometry);
    EXPECT_EQ(dsv4Geom.kvSourceLayerIds.size(), 4U);
    ASSERT_TRUE(dsv4Geom.candidateSourceLayerId.has_value());
    EXPECT_EQ(*dsv4Geom.candidateSourceLayerId, 20U);
    EXPECT_FALSE(engineSpec.supportsLayerwise);
}

TEST(KvOffsetMapTest, ModelSpecLoaderRejectsInvalidCandidateAndZeroRatioSourceLayer)
{
    const std::string path = "kv-offset-map-bad-spec-test.json";
    ModelSpecRegistry registry;

    // candidate_source_layer_id not listed in kv_source_layer_ids is rejected.
    {
        std::ofstream file(path);
        file << R"({
  "bad-cand": {
    "arch": "dsv4",
    "num_hidden_layers": 4,
    "head_dim": 512,
    "index_head_dim": 128,
    "compress_ratios": [0, 2, 2, 1],
    "kv_source_layer_ids": [1, 2],
    "candidate_source_layer_id": 3,
    "engines": { "vllm_ascend": { "supports_layerwise": false } }
  }
})";
    }
    EXPECT_EQ(LoadModelSpecsFromFile(path, registry).code, StatusCode::INVALID_ARGUMENT);

    // kv_source_layer_id pointing to a compress_ratio=0 layer is rejected.
    {
        std::ofstream file(path);
        file << R"({
  "bad-ratio": {
    "arch": "dsv4",
    "num_hidden_layers": 4,
    "head_dim": 512,
    "index_head_dim": 128,
    "compress_ratios": [0, 2, 2, 1],
    "kv_source_layer_ids": [0, 2],
    "engines": { "sglang": { "supports_layerwise": false, "supports_direct_linker": true } }
  }
})";
    }
    EXPECT_EQ(LoadModelSpecsFromFile(path, registry).code, StatusCode::INVALID_ARGUMENT);

    std::remove(path.c_str());
}


TEST(KvOffsetMapTest, ModelSpecLoaderRequiresCompleteDsv4SourceGeometry)
{
    const std::string path = "kv-dsv4-incomplete-test.json";
    std::ofstream(path) << R"({
      "deepseek-v4.1-flash": {
        "arch": "dsv4", "num_hidden_layers": 4, "compress_ratios": [0,2,2],
        "kv_source_layer_ids": [1], "engines": {"sglang": {"supports_direct_linker":true}}
      }
    })";
    ModelSpecRegistry registry;
    EXPECT_EQ(LoadModelSpecsFromFile(path, registry).code, StatusCode::INVALID_ARGUMENT);
    std::remove(path.c_str());
}

TEST(KvOffsetMapTest, ConnectorKeysSelectTheComputedNamespaces)
{
    KeyResolutionConfig cfg;
    cfg.engine = InferenceEngine::SGLANG;
    auto resolver = CreateDefaultKeyResolver(cfg, 0U);
    ResolvedCacheKey resolved;
    const std::vector<std::string> pools{
        "k", "indexer", "deepseek_v4_c1", "deepseek_v4_c1_indexer",
        "deepseek_v4_c2", "deepseek_v4_c2_indexer", "swa"};
    // SGLang v0.5.23 _storage_suffix omits the TP rank for replicated MLA pools.
    for (const auto& pool : pools) {
        const auto key = "deadcafe0000_cp0_pp0_" + pool;
        ASSERT_TRUE(resolver->Resolve(CacheKey::FromString(key), "tenant-a", resolved).ok());
        EXPECT_EQ(resolved.gnsid, HashNamespace("tenant-a_" + pool + "_pp0"));
    }
    ASSERT_TRUE(resolver
                    ->Resolve(CacheKey::FromString("sglang_mooncake_store_warmup_key_deadbeef"),
                              "tenant-a", resolved)
                    .ok());
    EXPECT_EQ(resolved.gnsid, HashNamespace("tenant-a"));

    cfg.engine = InferenceEngine::VLLM_ASCEND;
    resolver = CreateDefaultKeyResolver(cfg, 0U);
    // vLLM-Ascend v0.30.0 _get_key_prefix keeps group and PP in each bulk key.
    for (const auto group : {0, 2, 11}) {
        const auto key = "deepseek-v4.1-flash@dcp:0@head_or_tp_rank:0@pp_rank:0@group:" +
                         std::to_string(group) + "@cache_role:kv@cache_family:default@deadcafe";
        ASSERT_TRUE(resolver->Resolve(CacheKey::FromString(key), "tenant-a", resolved).ok());
        EXPECT_EQ(resolved.gnsid, HashNamespace("tenant-a_group" + std::to_string(group) + "_pp0"));
    }
}

TEST(KvOffsetMapTest, InitWithoutModelKeepsManualNamespaceSizes)
{
    KvClientConfig cfg;
    cfg.keyResolution.engine = InferenceEngine::SGLANG;
    const auto gnsid = HashNamespace("legacy");
    std::unordered_map<std::uint32_t, std::size_t> sizes{{gnsid, 8192}};
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    ASSERT_TRUE(InitModelOffsetMaps(cfg, sizes, maps).ok());
    EXPECT_TRUE(maps.empty());
    ASSERT_EQ(sizes.size(), 1U);
    EXPECT_EQ(sizes.at(gnsid), 8192U);
}

TEST(KvOffsetMapTest, IdentityLayoutStillValidatesSliceBoundaries)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> maps;
    ASSERT_TRUE(BuildOffsetMaps({{"tenant-a", {256, 768}}}, 0, maps).ok());
    const auto gnsid = HashNamespace("tenant-a");
    OffsetMapAligner aligner{&maps};
    std::uint32_t offset = 256;
    EXPECT_TRUE(aligner.AlignEntry(gnsid, offset, 768).ok());
    EXPECT_EQ(offset, 256U);
    EXPECT_EQ(aligner.AlignEntry(gnsid, offset, 256).code, StatusCode::INVALID_ARGUMENT);
    offset = 512;
    EXPECT_EQ(aligner.AlignEntry(gnsid, offset, 512).code, StatusCode::INVALID_ARGUMENT);
}

TEST(KvOffsetMapTest, Glm53FlashVllmAscendHybridKdaDsaExactLayoutsAndGuards)
{
    std::unordered_map<std::uint32_t, NamespaceOffsetMap> mapsByGnsid;
    std::vector<NamespaceOffsetMap> ordered;

    // 1) vLLM-Ascend layerwise is unsupported (group1 KPool tail has prefix_cacheable=False).
    KvModelConfig vllmLayerwise;
    vllmLayerwise.name = "glm-5.3-flash";
    vllmLayerwise.baseKvns = "tenant-a";
    vllmLayerwise.blockSize = 4352;
    vllmLayerwise.kvDtype = "bf16";
    vllmLayerwise.tpSize = 1;
    vllmLayerwise.vllm.useLayerwise = true;
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmLayerwise, kAlignmentBytes,
                            mapsByGnsid)
            .code,
        StatusCode::UNSUPPORTED);

    // 2) SGLang v0.5.23 Direct Linker is unsupported (HybridLinearKVPool + DSATokenToKVPool).
    KvModelConfig sglangCfg;
    sglangCfg.name = "glm-5.3-flash";
    sglangCfg.baseKvns = "tenant-a";
    sglangCfg.blockSize = 256;
    sglangCfg.kvDtype = "bf16";
    sglangCfg.sglang.useDirectLinker = true;
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::SGLANG, sglangCfg, kAlignmentBytes, mapsByGnsid).code,
        StatusCode::UNSUPPORTED);

    // 3) vLLM-Ascend BF16 bulk TP=1 (block_size=4352, verified live on vllm-ascend v0.30.0):
    //    - group0: 11 DSA layers * [4,456,448 B MLA, 278,528 B BF16 KPool indexer] = 52,084,736 B
    //    - group1 skipped (KPool tail, prefix_cacheable=False)
    //    - group2: 12 KDA layers * [147,456 B conv, 4,194,304 B recurrent] = 52,101,120 B
    //    - group3: 11 KDA layers * [147,456 B conv, 4,194,304 B recurrent] = 47,759,360 B
    //    - group4: 11 KDA layers * [147,456 B conv, 4,194,304 B recurrent] = 47,759,360 B
    KvModelConfig vllmBf16 = vllmLayerwise;
    vllmBf16.vllm.useLayerwise = false;
    auto status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmBf16, kAlignmentBytes,
                                      mapsByGnsid, &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(ordered.size(), 4U);
    EXPECT_EQ(ordered[0].namespaceName, "tenant-a_group0_pp0");
    EXPECT_EQ(ordered[0].offsetMap.size(), 22U);
    EXPECT_EQ(ordered[0].offsetMap.at(0U).expectedLength, 4456448U);
    EXPECT_EQ(ordered[0].offsetMap.at(4456448U).expectedLength, 278528U);
    EXPECT_EQ(ordered[0].valueSizeBytes, 52084736U);
    EXPECT_EQ(ordered[1].namespaceName, "tenant-a_group2_pp0");
    EXPECT_EQ(ordered[1].offsetMap.size(), 24U);
    EXPECT_EQ(ordered[1].offsetMap.at(0U).expectedLength, 147456U);
    EXPECT_EQ(ordered[1].offsetMap.at(147456U).expectedLength, 4194304U);
    EXPECT_EQ(ordered[1].valueSizeBytes, 52101120U);
    EXPECT_EQ(ordered[2].namespaceName, "tenant-a_group3_pp0");
    EXPECT_EQ(ordered[2].offsetMap.size(), 22U);
    EXPECT_EQ(ordered[2].valueSizeBytes, 47759360U);
    EXPECT_EQ(ordered[3].namespaceName, "tenant-a_group4_pp0");
    EXPECT_EQ(ordered[3].offsetMap.size(), 22U);
    EXPECT_EQ(ordered[3].valueSizeBytes, 47759360U);

    // 4) vLLM-Ascend C8/INT8 bulk TP=1 (block_size=8320, verified live on vllm-ascend v0.30.0):
    //    - group0: 11 * [8320 * 528 = 4,392,960 B, (8320/4) * 256 = 532,480 B] = 54,179,840 B
    KvModelConfig vllmC8 = vllmBf16;
    vllmC8.kvDtype = "c8";
    vllmC8.blockSize = 8320;
    status = ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmC8, kAlignmentBytes, mapsByGnsid,
                                 &ordered);
    ASSERT_TRUE(status.ok()) << status.message;
    ASSERT_EQ(ordered.size(), 4U);
    EXPECT_EQ(ordered[0].offsetMap.at(0U).expectedLength, 4392960U);
    EXPECT_EQ(ordered[0].offsetMap.at(4392960U).expectedLength, 532480U);
    EXPECT_EQ(ordered[0].valueSizeBytes, 54179840U);

    // 5) TP=8 scaling (linear_num_heads=64 -> 8 local heads; C8 block_size=1152) & TP=64 512B pad:
    //    At TP=64, conv_state = 2,304 B (non-512B aligned -> +256 B padding per KDA layer!).
    KvModelConfig vllmC8Tp8 = vllmC8;
    vllmC8Tp8.tpSize = 8;
    vllmC8Tp8.blockSize = 1152;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmC8Tp8, kAlignmentBytes,
                                    mapsByGnsid, &ordered)
                    .ok());
    EXPECT_EQ(ordered[0].valueSizeBytes, 11U * (1152U * 528U + (1152U / 4U) * 256U));
    EXPECT_EQ(ordered[1].offsetMap.at(0U).expectedLength, 18432U);
    EXPECT_EQ(ordered[1].offsetMap.at(18432U).expectedLength, 524288U);

    KvModelConfig vllmBf16Tp64 = vllmBf16;
    vllmBf16Tp64.tpSize = 64;
    vllmBf16Tp64.blockSize = 128;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmBf16Tp64, kAlignmentBytes,
                                    mapsByGnsid, &ordered)
                    .ok());
    EXPECT_FALSE(ordered[1].isIdentity);
    EXPECT_EQ(ordered[1].offsetMap.at(0U).expectedLength, 2304U);
    EXPECT_EQ(ordered[1].offsetMap.at(2304U).asuOffset, 2560U);  // padded +256B
    EXPECT_EQ(ordered[1].offsetMap.at(2304U).expectedLength, 65536U);
    EXPECT_EQ(ordered[1].valueSizeBytes, 12U * (2560U + 65536U));

    // 6) MTP=1 (default num_spec=1 -> conv width 4) and MTP with num_speculative_tokens=2
    //    (engine reuses the 1 physical MTP DSA layer in group0, while KDA conv_state widens to
    //    width 5 = 245,760 B).
    KvModelConfig vllmMtp = vllmBf16;
    vllmMtp.vllm.mtpLayers = 1;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmMtp, kAlignmentBytes,
                                    mapsByGnsid, &ordered)
                    .ok());
    EXPECT_EQ(ordered[0].offsetMap.size(), 24U);
    EXPECT_EQ(ordered[1].offsetMap.at(0U).expectedLength, 196608U);  // 24576 * 4 * 2

    KvModelConfig vllmMtp2 = vllmMtp;
    vllmMtp2.vllm.numSpeculativeTokens = 2;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmMtp2, kAlignmentBytes,
                                    mapsByGnsid, &ordered)
                    .ok());
    EXPECT_EQ(ordered[0].offsetMap.size(), 24U);                     // still 11 + 1 reused MTP layer
    EXPECT_EQ(ordered[0].valueSizeBytes, 12U * (4456448U + 278528U));
    EXPECT_EQ(ordered[1].offsetMap.at(0U).expectedLength, 245760U);  // 24576 * 5 * 2
    EXPECT_EQ(ordered[1].valueSizeBytes, 12U * (245760U + 4194304U));
    EXPECT_EQ(ordered[2].valueSizeBytes, 11U * (245760U + 4194304U));
    EXPECT_EQ(ordered[3].valueSizeBytes, 11U * (245760U + 4194304U));

    // 7) mamba_cache_dtype=float32 widens conv_state to FP32 (294,912 B) and shifts effective
    //    block_size (TP=1 BF16: 4480, TP=1 C8: 8576).
    KvModelConfig vllmFp32Mamba = vllmBf16;
    vllmFp32Mamba.vllm.mambaCacheDtype = "float32";
    vllmFp32Mamba.blockSize = 4480;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmFp32Mamba, kAlignmentBytes,
                                    mapsByGnsid, &ordered)
                    .ok());
    EXPECT_EQ(ordered[0].valueSizeBytes, 11U * (4480U * 1024U + (4480U / 4U) * 256U));
    EXPECT_EQ(ordered[1].offsetMap.at(0U).expectedLength, 294912U);  // 24576 * 3 * 4
    EXPECT_EQ(ordered[1].valueSizeBytes, 12U * (294912U + 4194304U));
    EXPECT_EQ(ordered[2].valueSizeBytes, 11U * (294912U + 4194304U));

    KvModelConfig vllmC8Fp32Mamba = vllmC8;
    vllmC8Fp32Mamba.vllm.mambaCacheDtype = "float32";
    vllmC8Fp32Mamba.blockSize = 8576;
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmC8Fp32Mamba, kAlignmentBytes,
                                    mapsByGnsid, &ordered)
                    .ok());
    EXPECT_EQ(ordered[0].valueSizeBytes, 11U * (8576U * 528U + (8576U / 4U) * 256U));
    EXPECT_EQ(ordered[1].offsetMap.at(0U).expectedLength, 294912U);

    // 8) FP8 requires A5 (FP8_ATTENTION); fp8_e4m3 and turboquant_4bit_nc are unsupported on
    //    vllm-ascend v0.30.0 glm5_next.
    KvModelConfig vllmFp8A5 = vllmC8;
    vllmFp8A5.kvDtype = "fp8";
    vllmFp8A5.vllm.hardwareProfile = "a5";
    ASSERT_TRUE(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmFp8A5, kAlignmentBytes,
                                    mapsByGnsid, &ordered)
                    .ok());
    EXPECT_EQ(ordered[0].valueSizeBytes, 54179840U);

    KvModelConfig vllmFp8A2 = vllmFp8A5;
    vllmFp8A2.vllm.hardwareProfile = "a2_a3";
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmFp8A2, kAlignmentBytes, mapsByGnsid)
            .code,
        StatusCode::UNSUPPORTED);

    KvModelConfig vllmFp8E4m3 = vllmC8;
    vllmFp8E4m3.kvDtype = "fp8_e4m3";
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmFp8E4m3, kAlignmentBytes, mapsByGnsid)
            .code,
        StatusCode::UNSUPPORTED);

    KvModelConfig vllmTq4 = vllmBf16;
    vllmTq4.kvDtype = "turboquant_4bit_nc";
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, vllmTq4, kAlignmentBytes, mapsByGnsid)
            .code,
        StatusCode::UNSUPPORTED);

    // 9) Strict validation guards: too-small block_size, mismatched C8 block_size, non-BF16
    //    indexer_dtype, invalid tp_size, PP>1, num_spec>7, num_spec without mtp_layers.
    auto badBlock = vllmBf16;
    badBlock.blockSize = 128;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badBlock, kAlignmentBytes,
                                  mapsByGnsid)
                  .code,
              StatusCode::INVALID_ARGUMENT);

    auto badFp32Block = vllmFp32Mamba;
    badFp32Block.blockSize = 4352;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badFp32Block, kAlignmentBytes,
                                  mapsByGnsid)
                  .code,
              StatusCode::INVALID_ARGUMENT);

    auto badC8Block = vllmC8;
    badC8Block.blockSize = 8448;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badC8Block, kAlignmentBytes,
                                  mapsByGnsid)
                  .code,
              StatusCode::INVALID_ARGUMENT);

    auto badSpecNoMtp = vllmBf16;
    badSpecNoMtp.vllm.numSpeculativeTokens = 2;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badSpecNoMtp, kAlignmentBytes,
                                  mapsByGnsid)
                  .code,
              StatusCode::INVALID_ARGUMENT);

    auto badSpecTooBig = vllmMtp;
    badSpecTooBig.vllm.numSpeculativeTokens = 8;
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badSpecTooBig, kAlignmentBytes,
                                  mapsByGnsid)
                  .code,
              StatusCode::INVALID_ARGUMENT);

    auto badIdxDtype = vllmBf16;
    badIdxDtype.indexerDtype = "int8";
    EXPECT_EQ(ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badIdxDtype, kAlignmentBytes,
                                  mapsByGnsid)
                  .code,
              StatusCode::UNSUPPORTED);

    auto badTp = vllmBf16;
    badTp.tpSize = 3;
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badTp, kAlignmentBytes, mapsByGnsid).code,
        StatusCode::INVALID_ARGUMENT);

    auto badPp = vllmBf16;
    badPp.ppSize = 2;
    EXPECT_EQ(
        ComputeKvOffsetMaps(InferenceEngine::VLLM_ASCEND, badPp, kAlignmentBytes, mapsByGnsid).code,
        StatusCode::UNSUPPORTED);
}

TEST(KvOffsetMapTest, JsonUtilsParsesValuesExtractsFieldsAndRejectsMalformedJson)
{
    JsonValue root;
    ASSERT_TRUE(
        ParseJson(
            R"({"name":"glm\t5","flag":true,"u32":42,"u64":5000000000,"arr":[1,2],"nil":null})",
            root)
            .ok());
    ASSERT_EQ(root.type, JsonValue::Type::OBJECT);
    std::string name;
    bool flag = false;
    std::uint32_t u32 = 0;
    std::uint64_t u64 = 0;
    std::vector<std::uint32_t> arr;
    ASSERT_TRUE(GetField(root.objectValue, "name", name).ok());
    ASSERT_TRUE(TryGetField(root.objectValue, "flag", flag).ok());
    ASSERT_TRUE(TryGetField(root.objectValue, "u32", u32).ok());
    ASSERT_TRUE(TryGetField(root.objectValue, "u64", u64).ok());
    ASSERT_TRUE(TryGetField(root.objectValue, "arr", arr).ok());
    EXPECT_EQ(name, "glm\t5");
    EXPECT_TRUE(flag);
    EXPECT_EQ(u32, 42U);
    EXPECT_EQ(u64, 5000000000ULL);
    EXPECT_EQ(arr, (std::vector<std::uint32_t>{1U, 2U}));
    EXPECT_EQ(TryGetField(root.objectValue, "u64", u32).code, StatusCode::INVALID_ARGUMENT);

    const char* badJson[] = {R"({"a":01})", R"({"a":1.5})", R"({"a":1,"a":2})",
                             "{\"a\":\"bad\x01ctrl\"}", R"({"a":1} trailing)"};
    for (const char* bad : badJson) {
        EXPECT_EQ(ParseJson(bad, root).code, StatusCode::INVALID_ARGUMENT);
    }
    const std::string deep = std::string(70, '[') + std::string(70, ']');
    EXPECT_EQ(ParseJson(deep, root).code, StatusCode::INVALID_ARGUMENT);
}

}  // namespace
}  // namespace kv::test
