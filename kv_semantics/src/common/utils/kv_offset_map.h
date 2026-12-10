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

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
#include "kv_types.h"

namespace kv {

// sglang v0.5.23 MooncakeStore.__init__ unconditionally puts/gets a 4096-byte warmup object on
// baseKvns (no _cp/_pp/_pool suffix). Shared by kv_ns_size_tool and InitModelOffsetMaps.
constexpr std::size_t kSglangWarmupObjectBytes = 4096U;

// Unified intermediate representation emitted by Layer 2 transport-path expanders.
struct NamespaceSlicePlan {
    std::string namespaceName;
    std::vector<std::uint64_t> sliceLengths;
};

// Single full-slice entry inside a NamespaceOffsetMap (O(1) hot-path lookup).
struct OffsetMapEntry {
    std::uint32_t asuOffset{0};
    std::uint32_t expectedLength{0};
};

// Complete read-only offset layout for one final ASU namespace (Layer 3 output).
struct NamespaceOffsetMap {
    std::string namespaceName;
    std::uint32_t gnsid{0};
    std::size_t rawTotalBytes{0};
    std::size_t valueSizeBytes{0};
    bool isIdentity{false};
    // Kept populated even when isIdentity == true so the hot path performs uniform
    // rawOffset + length == expectedLength validation across all model namespaces.
    std::unordered_map<std::uint32_t, OffsetMapEntry> offsetMap;
};

// Tracks which model.* prefixes were seen during config parsing to reject cross-engine mismatches.
struct ModelConfigParseTracker {
    bool anyModelKey{false};
    bool anyVllmKey{false};
    bool anySglangKey{false};
};

// Parses a single model.* / model.vllm.* / model.sglang.* key-value pair.
// Sets handled=true if key starts with "model.". Shared by KvClientConfig::LoadFromFile and CLI.
Status TryParseModelConfigKey(std::string_view key, std::string_view value,
                              KvModelConfig& modelConfig, ModelConfigParseTracker& tracker,
                              bool& handled);

// Validates cross-engine isolation and required model.name after all config lines are parsed.
Status ValidateParsedModelConfig(InferenceEngine engine, const KvModelConfig& modelConfig,
                                 const ModelConfigParseTracker& tracker);

// Parses a comma-separated client.namespace_value_sizes value ("ns1:size1,ns2:size2").
// Shared by KvClientConfig::LoadFromFile and LoadModelLayoutInputFromFile so CLI and Init agree.
Status ParseNamespaceValueSizes(std::string_view value,
                                std::unordered_map<std::string, std::size_t>& outSizes,
                                std::vector<std::string>* outOrder = nullptr);

// Lightweight standalone loader used by kv_ns_size_tool (zero dependency on libkv_client).
// Parses inference.engine, client.offset_alignment, client.namespace_value_sizes, and model.*.
Status LoadModelLayoutInputFromFile(const std::string& configPath, KvClientConfig& outConfig,
                                    std::vector<std::string>* outManualOrder = nullptr);

// Layer 3: model- and engine-agnostic offset map builder using uint64 accumulation + strict checks.
Status BuildOffsetMaps(const std::vector<NamespaceSlicePlan>& plans, std::uint32_t alignment,
                       std::unordered_map<std::uint32_t, NamespaceOffsetMap>& outByGnsid,
                       std::vector<NamespaceOffsetMap>* outOrdered = nullptr);

// Full 3-layer pipeline: Layer 1 (model-configs.json) -> Layer 2 (expander) -> Layer 3 (builder).
Status ComputeKvOffsetMaps(InferenceEngine engine, const KvModelConfig& modelConfig,
                           int offsetAlignmentBytes,
                           std::unordered_map<std::uint32_t, NamespaceOffsetMap>& outByGnsid,
                           std::vector<NamespaceOffsetMap>* outOrdered = nullptr,
                           const std::string& specsFileOverride = "");

// Client Init helper: builds model offset maps, cross-checks and populates valueSizesByGnsid,
// and auto-registers SGLang's 4096-byte baseKvns warmup passthrough when not overridden.
// When outOrderedValueSizes is non-null, appends the ordered (namespace, value_size) entries
// produced by the model layout and SGLang warmup registration (for CLI/Init parity).
Status InitModelOffsetMaps(
    const KvClientConfig& config,
    std::unordered_map<std::uint32_t, std::size_t>& valueSizesByGnsid,
    std::unordered_map<std::uint32_t, NamespaceOffsetMap>& outOffsetMaps,
    const std::string& specsFileOverride = "",
    std::vector<std::pair<std::string, std::size_t>>* outOrderedValueSizes = nullptr);

// Stateless per-batch O(1) offset aligner with gnsid caching and non-model warmup passthrough.
// Keeps 512B alignment lookup, exact slice-length verification, and 24-bit wire cap self-contained.
struct OffsetMapAligner {
    const std::unordered_map<std::uint32_t, NamespaceOffsetMap>* offsetMaps{nullptr};
    const std::unordered_map<std::uint32_t, std::size_t>* valueSizes{nullptr};
    std::uint32_t lastGnsid{0};
    bool hasCachedGnsid{false};
    const NamespaceOffsetMap* activeMap{nullptr};
    std::size_t passthroughLimit{0};

    Status AlignEntry(std::uint32_t gnsid, std::uint32_t& offset, std::uint64_t length);
};

// Computes the 32-bit gnsid for a resolved namespace string (matches KeyResolver's XXH32 hash).
std::uint32_t ComputeNamespaceGnsid(std::string_view kvns);

}  // namespace kv
