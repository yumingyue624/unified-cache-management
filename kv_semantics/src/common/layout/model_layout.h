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
#include <vector>
#include "kv_types.h"
#include "model_spec.h"

namespace kv {

struct NamespaceLayout;

// The wire protocol reserves 24 bits for each slice length.
constexpr std::uint64_t kMaxProtocolSliceLength = 0xFFFFFFULL;

// Source ranges are expressed in bytes before offset alignment.
struct NamespaceSource {
    std::string namespaceName;
    std::uint64_t baseOffset;
    std::uint64_t sourceSize;
};

struct NamespaceSlicePlan {
    std::string namespaceName;
    // Slice lengths in bytes, ordered by raw offset before ASU alignment.
    std::vector<std::uint64_t> sliceLengths;
    std::vector<NamespaceSource> sources{};
};

Status ComputeModelLayout(InferenceEngine engine, const KvModelConfig& modelConfig,
                          std::vector<NamespaceSlicePlan>& plans);

// Build logical namespace sizes and group ranges before applying ASU padding.
Status BuildNamespaceMappings(const std::vector<NamespaceSlicePlan>& plans,
                              NamespaceLayout& layout);

// Aligns each slice start and returns the byte size without trailing padding.
Status ComputeNamespaceSize(const NamespaceSlicePlan& plan, std::size_t& valueSize,
                            std::vector<std::uint32_t>* sliceOffsets = nullptr);

}  // namespace kv
