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
#include "utils/config_utils.h"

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
                           std::uint32_t offsetAlignmentBytes,
                           std::unordered_map<std::uint32_t, NamespaceOffsetMap>& outByGnsid,
                           std::vector<NamespaceOffsetMap>* outOrdered, NamespaceMappings* mappings)
{
    std::vector<NamespaceSlicePlan> plans;
    auto status = ComputeModelLayout(engine, modelConfig, plans);
    if (!status.ok()) { return status; }
    status = BuildOffsetMaps(plans, offsetAlignmentBytes, outByGnsid, outOrdered);
    if (!status.ok() || !mappings) { return status; }

    mappings->clear();
    for (const auto& plan : plans) {
        if (plan.sources.empty()) { continue; }
        const auto target = HashNamespace(plan.namespaceName);
        for (const auto& source : plan.sources) {
            const auto id = HashNamespace(source.namespaceName);
            // BuildOffsetMaps has checked the entire value against the wire offset limit.
            NamespaceMapping mapping{target, static_cast<std::uint32_t>(source.baseOffset),
                                     static_cast<std::uint32_t>(source.sourceSize)};
            if (outByGnsid.count(id) || !mappings->emplace(id, mapping).second) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "conflicting source namespace: " + source.namespaceName);
            }
        }
    }
    return Status::OK();
}

Status InitModelOffsetMaps(const KvClientConfig& config,
                           std::unordered_map<std::uint32_t, std::size_t>& valueSizesByGnsid,
                           std::unordered_map<std::uint32_t, NamespaceOffsetMap>& outOffsetMaps,
                           NamespaceMappings& mappings)
{
    outOffsetMaps.clear();
    mappings.clear();
    // Programmatic clients can bypass LoadFromFile, including in non-model mode.
    if (config.offsetAlignmentBytes < 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "client.offset_alignment cannot be negative");
    }
    KvModelConfig model;
    auto status = BuildModelConfigFromAttrs(config.attrs, config.keyResolution.engine, model);
    if (!status.ok()) { return status; }
    if (!model.Enabled()) { return Status::OK(); }
    status = ComputeKvOffsetMaps(config.keyResolution.engine, model,
                                 static_cast<std::uint32_t>(config.offsetAlignmentBytes),
                                 outOffsetMaps, nullptr, &mappings);
    if (!status.ok()) { return status; }
    for (const auto& source : mappings) {
        if (valueSizesByGnsid.count(source.first)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "configure the merged namespace size instead of a source group");
        }
    }
    for (const auto& [gnsid, nsMap] : outOffsetMaps) {
        status = RegisterNamespaceSize(valueSizesByGnsid, gnsid, nsMap.namespaceName,
                                       nsMap.valueSizeBytes);
        if (!status.ok()) { return status; }
    }
    if (config.keyResolution.engine == InferenceEngine::SGLANG) {
        const auto& name = model.baseKvns;
        return RegisterNamespaceSize(valueSizesByGnsid, HashNamespace(name), name,
                                     kSglangWarmupObjectBytes);
    }
    return Status::OK();
}

Status OffsetMapAligner::AlignEntry(std::uint32_t gnsid, std::uint32_t& offset,
                                    std::uint64_t length)
{
    if (!hasCachedGnsid || gnsid != lastGnsid) {
        lastGnsid = gnsid;
        hasCachedGnsid = true;
        activeMap = nullptr;
        passthroughLimit = 0;
        if (const auto nsIt = offsetMaps.find(lastGnsid); nsIt != offsetMaps.end()) {
            activeMap = &nsIt->second;
        } else if (const auto size = valueSizes.find(lastGnsid); size != valueSizes.end()) {
            // A manually configured object such as the SGLang warmup has no slice plan.
            passthroughLimit = size->second;
        }
    }

    if (activeMap == nullptr) {
        if (passthroughLimit > 0 && offset == 0 && length > 0 &&
            length <= kMaxProtocolSliceLength && length <= passthroughLimit) {
            return Status::OK();
        }
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "offset map not configured for gnsid=" + std::to_string(lastGnsid));
    }

    const auto offIt = activeMap->offsetMap.find(offset);
    if (offIt == activeMap->offsetMap.end()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "raw offset not found in offset map: offset=" +
                                 std::to_string(offset) + " gnsid=" + std::to_string(lastGnsid));
    }
    if (length != offIt->second.expectedLength) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "slice length mismatch with offset map: length=" + std::to_string(length) +
                " expected=" + std::to_string(offIt->second.expectedLength));
    }
    if (!activeMap->isIdentity) { offset = offIt->second.asuOffset; }
    return Status::OK();
}

}  // namespace kv
