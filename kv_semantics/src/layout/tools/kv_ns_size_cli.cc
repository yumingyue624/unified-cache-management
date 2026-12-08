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
#include <iostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include "kv_offset_map.h"

namespace {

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

    kv::InferenceEngine engine = kv::InferenceEngine::GENERIC;
    int offsetAlignmentBytes = kv::kAlignmentBytes;
    kv::KvModelConfig modelConfig;
    auto status = kv::LoadModelLayoutInputFromFile(configPath, engine, offsetAlignmentBytes,
                                                   modelConfig);
    if (!status.ok()) {
        std::cerr << "Error: " << status.message << "\n";
        return 1;
    }

    std::unordered_map<std::uint32_t, kv::NamespaceOffsetMap> offsetMapsByGnsid;
    std::vector<kv::NamespaceOffsetMap> orderedMaps;
    status = kv::ComputeKvOffsetMaps(engine, modelConfig, offsetAlignmentBytes, offsetMapsByGnsid,
                                     &orderedMaps);
    if (!status.ok()) {
        std::cerr << "Error: " << status.message << "\n";
        return 1;
    }

    // stdout strictly emits ONLY '<namespace>:<value_size>' lines.
    for (const auto& nsMap : orderedMaps) {
        std::cout << nsMap.namespaceName << ":" << nsMap.valueSizeBytes << "\n";
    }
    // Mirror InitModelOffsetMaps: sglang v0.5.23 MooncakeStore.__init__ unconditionally runs
    // warmup() with a 4096-byte object on baseKvns.
    if (engine == kv::InferenceEngine::SGLANG && !modelConfig.baseKvns.empty()) {
        std::cout << modelConfig.baseKvns << ":" << kv::kSglangWarmupObjectBytes << "\n";
    }
    return 0;
}
