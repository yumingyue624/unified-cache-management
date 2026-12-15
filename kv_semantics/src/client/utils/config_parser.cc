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
#include "config_utils.h"
#include "parser_common.h"

namespace kv {

Status ParseInferenceEngine(const std::string& value, InferenceEngine& engine)
{
    if (value == "vllm_ascend") {
        engine = InferenceEngine::VLLM_ASCEND;
    } else if (value == "sglang") {
        engine = InferenceEngine::SGLANG;
    } else if (value == "generic") {
        engine = InferenceEngine::GENERIC;
    } else {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "Unrecognized inference.engine='" + value + "'");
    }
    return Status::OK();
}

Status ParseOffsetAlignment(const std::string& value, int& alignmentBytes)
{
    int parsed = 0;
    if (!TryParseConfigInteger(value, parsed) || parsed < 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "invalid offset alignment in bytes: " + value);
    }
    alignmentBytes = parsed;
    return Status::OK();
}

Status ParseNamespaceValueSizes(const std::string& value,
                                std::unordered_map<std::string, std::size_t>& outSizes,
                                std::vector<std::string>* outOrder)
{
    for (const auto& entry : SplitConfigValue(value, ',')) {
        const auto pos = entry.rfind(':');
        const auto namespaceName = TrimConfigValue(entry.substr(0, pos));
        std::size_t bytes = 0;
        if (pos == std::string::npos || namespaceName.empty() ||
            !TryParseConfigInteger(TrimConfigValue(entry.substr(pos + 1)), bytes) || bytes == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid namespace size: " + entry);
        }
        if (!outSizes.emplace(namespaceName, bytes).second) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "duplicate namespace: " + namespaceName);
        }
        if (outOrder != nullptr) { outOrder->push_back(namespaceName); }
    }
    return Status::OK();
}

Status RegisterNamespaceSize(std::unordered_map<std::uint32_t, std::size_t>& sizes,
                             std::uint32_t gnsid, const std::string& name, std::size_t bytes)
{
    const auto [it, inserted] = sizes.emplace(gnsid, bytes);
    if (!inserted && it->second != bytes) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "conflicting namespace_value_sizes for '" + name + "': configured=" +
                                 std::to_string(it->second) + " expected=" + std::to_string(bytes));
    }
    return Status::OK();
}

}  // namespace kv
