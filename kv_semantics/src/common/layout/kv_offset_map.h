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
#include <unordered_map>
#include <vector>
#include "kv_types.h"
#include "model_layout.h"

namespace kv {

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
    // Identity maps also retain slice lengths for validation.
    std::unordered_map<std::uint32_t, OffsetMapEntry> offsetMap;
};

// Layer 3: model- and engine-agnostic offset map builder using uint64 accumulation + strict checks.
Status BuildOffsetMaps(const std::vector<NamespaceSlicePlan>& plans, std::uint32_t alignment,
                       std::unordered_map<std::uint32_t, NamespaceOffsetMap>& outByGnsid,
                       std::vector<NamespaceOffsetMap>* outOrdered = nullptr);

// Full 3-layer pipeline: Layer 1 (built-in model spec) -> Layer 2 (expander) -> Layer 3 (builder).
Status ComputeKvOffsetMaps(InferenceEngine engine, const KvModelConfig& modelConfig,
                           std::uint32_t offsetAlignmentBytes,
                           std::unordered_map<std::uint32_t, NamespaceOffsetMap>& outByGnsid,
                           std::vector<NamespaceOffsetMap>* outOrdered = nullptr);

}  // namespace kv
