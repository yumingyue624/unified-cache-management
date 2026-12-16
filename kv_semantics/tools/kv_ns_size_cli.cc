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
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "key_resolver.h"
#include "model_layout.h"
#include "model_spec.h"
#include "parser_common.h"
#include "utils/config_utils.h"

namespace {

kv::Status LoadToolConfig(const std::string& path, kv::KvClientConfig& config,
                          std::vector<std::string>& manualOrder)
{
    std::ifstream file(path);
    if (!file.is_open()) {
        return kv::Status::Error(kv::StatusCode::NOT_FOUND, "failed to open config file: " + path);
    }
    std::string line;
    while (std::getline(file, line)) {
        line = kv::TrimConfigValue(line);
        if (line.empty() || line[0] == '#') { continue; }
        const auto pos = line.find('=');
        if (pos == std::string::npos) { continue; }
        const auto key = kv::TrimConfigValue(line.substr(0, pos));
        const auto value = kv::TrimConfigValue(line.substr(pos + 1));
        if (key == "inference.engine") {
            auto status = kv::ParseInferenceEngine(value, config.keyResolution.engine);
            if (!status.ok()) { config.keyResolution.engine = kv::InferenceEngine::GENERIC; }
        } else if (key == "client.namespace_value_sizes") {
            auto status =
                kv::ParseNamespaceValueSizes(value, config.namespaceValueSizes, &manualOrder);
            if (!status.ok()) { return status; }
        } else if (key == "client.offset_alignment") {
            auto status = kv::ParseOffsetAlignment(value, config.offsetAlignmentBytes);
            if (!status.ok()) { return status; }
        } else if (key.rfind("model.", 0) == 0) {
            config.attrs[key] = value;
        }
    }
    return kv::Status::OK();
}

kv::Status CollectNamespaceSizes(const kv::KvClientConfig& config,
                                 const std::vector<std::string>& manualOrder,
                                 std::vector<std::pair<std::string, std::size_t>>& ordered)
{
    const auto engine = config.keyResolution.engine;
    kv::KvModelConfig model;
    auto status = kv::BuildModelConfigFromAttrs(config.attrs, engine, model);
    if (!status.ok()) { return status; }
    if (!model.Enabled()) {
        return kv::Status::Error(kv::StatusCode::INVALID_ARGUMENT, "model.name is not configured");
    }
    std::unordered_map<std::uint32_t, std::size_t> sizes;
    for (const auto& name : manualOrder) {
        status = kv::RegisterNamespaceSize(sizes, kv::HashNamespace(name), name,
                                           config.namespaceValueSizes.at(name));
        if (!status.ok()) { return status; }
    }
    std::vector<kv::NamespaceSlicePlan> plans;
    status = kv::ComputeModelLayout(engine, model, plans);
    if (!status.ok()) { return status; }
    std::unordered_set<std::uint32_t> emitted;
    for (const auto& plan : plans) {
        for (const auto& source : plan.sources) {
            if (sizes.count(kv::HashNamespace(source.namespaceName))) {
                return kv::Status::Error(
                    kv::StatusCode::INVALID_ARGUMENT,
                    "configure " + plan.namespaceName + " instead of " + source.namespaceName);
            }
        }
        const auto id = kv::HashNamespace(plan.namespaceName);
        if (!emitted.insert(id).second) {
            return kv::Status::Error(
                kv::StatusCode::INVALID_ARGUMENT,
                "duplicate namespace or hash collision: " + plan.namespaceName);
        }
        std::size_t bytes = 0;
        status = kv::ComputeNamespaceSize(
            plan, static_cast<std::uint32_t>(config.offsetAlignmentBytes), bytes);
        if (!status.ok()) { return status; }
        status = kv::RegisterNamespaceSize(sizes, id, plan.namespaceName, bytes);
        if (!status.ok()) { return status; }
        ordered.emplace_back(plan.namespaceName, bytes);
    }
    if (engine == kv::InferenceEngine::SGLANG) {
        const auto& name = model.baseKvns;
        const auto id = kv::HashNamespace(name);
        status = kv::RegisterNamespaceSize(sizes, id, name, kv::kSglangWarmupObjectBytes);
        if (!status.ok()) { return status; }
        if (emitted.insert(id).second) { ordered.emplace_back(name, kv::kSglangWarmupObjectBytes); }
    }
    for (const auto& name : manualOrder) {
        if (emitted.insert(kv::HashNamespace(name)).second) {
            ordered.emplace_back(name, config.namespaceValueSizes.at(name));
        }
    }
    return kv::Status::OK();
}

void PrintUsage(const char* prog)
{
    std::cerr << "Usage: " << prog << " --config <kv_test_aicpu.conf>\n"
              << "Outputs ONLY '<namespace>:<value_size>' lines to stdout for ASU DM setup.\n";
}

}  // namespace

int main(int argc, char** argv)
{
    std::string configPath;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            PrintUsage(argv[0]);
            return 0;
        }
        if ((arg == "--config" || arg == "-c") && i + 1 < argc) {
            configPath = argv[++i];
            continue;
        }
        if (arg.rfind("--config=", 0) == 0) {
            configPath = std::string(arg.substr(9));
            continue;
        }
        if (!arg.empty() && arg[0] != '-' && configPath.empty()) {
            configPath = std::string(arg);
            continue;
        }
        std::cerr << "Error: unrecognized argument '" << arg << "'\n";
        PrintUsage(argv[0]);
        return 2;
    }

    if (configPath.empty()) {
        std::cerr << "Error: --config <path> is required\n";
        PrintUsage(argv[0]);
        return 2;
    }

    kv::KvClientConfig clientConfig;
    std::vector<std::string> manualOrder;
    auto status = LoadToolConfig(configPath, clientConfig, manualOrder);
    if (!status.ok()) {
        std::cerr << "Error: " << status.message << "\n";
        return 1;
    }

    std::vector<std::pair<std::string, std::size_t>> ordered;
    status = CollectNamespaceSizes(clientConfig, manualOrder, ordered);
    if (!status.ok()) {
        std::cerr << "Error: " << status.message << "\n";
        return 1;
    }
    for (const auto& [name, bytes] : ordered) { std::cout << name << ":" << bytes << "\n"; }
    return 0;
}
