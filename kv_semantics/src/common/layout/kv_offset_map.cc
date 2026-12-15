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
#include <utility>
#include "key_resolver.h"

namespace kv {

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

    std::vector<std::uint32_t> offsets;
    for (const auto& plan : plans) {
        NamespaceOffsetMap entryMap;
        entryMap.namespaceName = plan.namespaceName;
        entryMap.gnsid = HashNamespace(plan.namespaceName);

        if (const auto dup = built.find(entryMap.gnsid); dup != built.end()) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "gnsid collision or duplicate namespace: '" + plan.namespaceName +
                                     "' vs '" + dup->second.namespaceName + "'");
        }

        auto status = ComputeNamespaceSize(plan, alignment, entryMap.valueSizeBytes, &offsets);
        if (!status.ok()) { return status; }
        entryMap.offsetMap.reserve(offsets.size());
        std::uint32_t rawOffset = 0;
        for (std::size_t i = 0; i < offsets.size(); ++i) {
            const auto length = static_cast<std::uint32_t>(plan.sliceLengths[i]);
            entryMap.offsetMap.emplace(rawOffset, OffsetMapEntry{offsets[i], length});
            rawOffset += length;
        }
        entryMap.rawTotalBytes = rawOffset;
        entryMap.isIdentity = entryMap.valueSizeBytes == rawOffset;

        orderedGnsids.push_back(entryMap.gnsid);
        built.emplace(entryMap.gnsid, std::move(entryMap));
    }

    if (outOrdered != nullptr) {
        outOrdered->clear();
        outOrdered->reserve(orderedGnsids.size());
        for (const std::uint32_t gnsid : orderedGnsids) { outOrdered->push_back(built.at(gnsid)); }
    }
    outByGnsid = std::move(built);
    return Status::OK();
}

Status ComputeKvOffsetMaps(InferenceEngine engine, const KvModelConfig& modelConfig,
                           int offsetAlignmentBytes,
                           std::unordered_map<std::uint32_t, NamespaceOffsetMap>& outByGnsid,
                           std::vector<NamespaceOffsetMap>* outOrdered)
{
    if (offsetAlignmentBytes < 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "client.offset_alignment cannot be negative");
    }

    std::vector<NamespaceSlicePlan> plans;
    auto status = ComputeModelLayout(engine, modelConfig, plans);
    if (!status.ok()) { return status; }
    return BuildOffsetMaps(plans, static_cast<std::uint32_t>(offsetAlignmentBytes), outByGnsid,
                           outOrdered);
}

}  // namespace kv
