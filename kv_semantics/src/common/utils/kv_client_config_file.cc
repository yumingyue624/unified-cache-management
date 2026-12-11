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
#include "kv_client_config_file.h"
#include <algorithm>
#include <cctype>
#include <charconv>
#include <fstream>
#include <string_view>
#include "config_value.h"

namespace kv {
namespace {

// Tracks which model.* prefixes were seen during config parsing to reject cross-engine mismatches.
// model.* prefixes were seen during config parsing to reject cross-engine mismatches.
struct ModelConfigParseTracker {
    bool anyModelKey{false};
    bool anyVllmKey{false};
    bool anySglangKey{false};
};

template <typename Integer>
bool ParseInteger(std::string_view text, Integer& value)
{
    if (text.empty()) { return false; }
    const auto* end = text.data() + text.size();
    const auto [rest, error] = std::from_chars(text.data(), end, value);
    return error == std::errc{} && rest == end;
}

bool ParseBool(const std::string& text, bool& value)
{
    std::string lower = text;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (lower == "1" || lower == "true") {
        value = true;
        return true;
    }
    if (lower == "0" || lower == "false") {
        value = false;
        return true;
    }
    return false;
}

Status TryParseModelConfigKey(std::string_view key, const std::string& val,
                              KvModelConfig& modelConfig, ModelConfigParseTracker& tracker,
                              bool& handled)
{
    constexpr std::string_view kModelPrefix = "model.";
    if (key.size() < kModelPrefix.size() || key.substr(0, kModelPrefix.size()) != kModelPrefix) {
        handled = false;
        return Status::OK();
    }
    handled = true;
    tracker.anyModelKey = true;

    constexpr std::string_view kVllmPrefix = "model.vllm.";
    constexpr std::string_view kSglangPrefix = "model.sglang.";
    if (key.size() >= kVllmPrefix.size() && key.substr(0, kVllmPrefix.size()) == kVllmPrefix) {
        tracker.anyVllmKey = true;
    } else if (key.size() >= kSglangPrefix.size() &&
               key.substr(0, kSglangPrefix.size()) == kSglangPrefix) {
        tracker.anySglangKey = true;
    }

    // Common model.* keys.
    if (key == "model.name") {
        modelConfig.name = val;
        return Status::OK();
    }
    if (key == "model.base_kvns") {
        modelConfig.baseKvns = val;
        return Status::OK();
    }
    if (key == "model.block_size") {
        if (!ParseInteger(val, modelConfig.blockSize) || modelConfig.blockSize == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid model.block_size: " + val);
        }
        return Status::OK();
    }
    if (key == "model.kv_dtype") {
        modelConfig.kvDtype = val;
        return Status::OK();
    }
    if (key == "model.indexer_dtype") {
        modelConfig.indexerDtype = val;
        return Status::OK();
    }
    if (key == "model.pp_size") {
        if (!ParseInteger(val, modelConfig.ppSize) || modelConfig.ppSize == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid model.pp_size: " + val);
        }
        return Status::OK();
    }
    if (key == "model.pp_layer_counts") {
        modelConfig.ppLayerCounts.clear();
        if (val.empty()) { return Status::OK(); }
        std::size_t start = 0;
        while (start <= val.size()) {
            const std::size_t comma = val.find(',', start);
            const std::string token = TrimConfigValue(
                comma == std::string::npos ? val.substr(start) : val.substr(start, comma - start));
            std::uint32_t layers = 0;
            if (!ParseInteger(token, layers) || layers == 0) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "invalid model.pp_layer_counts entry: " + token);
            }
            modelConfig.ppLayerCounts.push_back(layers);
            if (comma == std::string::npos) { break; }
            start = comma + 1;
        }
        return Status::OK();
    }
    if (key == "model.tp_size") {
        if (!ParseInteger(val, modelConfig.tpSize) || modelConfig.tpSize == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid model.tp_size: " + val);
        }
        return Status::OK();
    }

    // vLLM-Ascend exclusive model.vllm.* keys.
    if (key == "model.vllm.use_layerwise") {
        if (!ParseBool(val, modelConfig.vllm.useLayerwise)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.use_layerwise: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.hardware_profile") {
        modelConfig.vllm.hardwareProfile = val;
        return Status::OK();
    }
    if (key == "model.vllm.mtp_layers") {
        if (!ParseInteger(val, modelConfig.vllm.mtpLayers)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.mtp_layers: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.num_speculative_tokens") {
        if (!ParseInteger(val, modelConfig.vllm.numSpeculativeTokens)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.num_speculative_tokens: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.mamba_cache_dtype") {
        modelConfig.vllm.mambaCacheDtype = val;
        return Status::OK();
    }
    if (key == "model.vllm.layerwise_max_transfer_bytes") {
        if (!ParseInteger(val, modelConfig.vllm.layerwiseMaxTransferBytes)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.layerwise_max_transfer_bytes: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.main_kv_stride_split") {
        if (!ParseBool(val, modelConfig.vllm.mainKvStrideSplit)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.main_kv_stride_split: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.indexer_stride_split") {
        if (!ParseBool(val, modelConfig.vllm.indexerStrideSplit)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.indexer_stride_split: " + val);
        }
        return Status::OK();
    }
    if (key == "model.vllm.bulk_coalesced_main_kv") {
        if (!ParseBool(val, modelConfig.vllm.bulkCoalescedMainKv)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.vllm.bulk_coalesced_main_kv: " + val);
        }
        return Status::OK();
    }

    // SGLang exclusive model.sglang.* keys.
    if (key == "model.sglang.use_direct_linker") {
        if (!ParseBool(val, modelConfig.sglang.useDirectLinker)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.sglang.use_direct_linker: " + val);
        }
        return Status::OK();
    }
    if (key == "model.sglang.attn_backend") {
        modelConfig.sglang.attnBackend = val;
        return Status::OK();
    }
    if (key == "model.sglang.draft_mode") {
        modelConfig.sglang.draftMode = val;
        return Status::OK();
    }
    if (key == "model.sglang.draft_layers") {
        if (!ParseInteger(val, modelConfig.sglang.draftLayers)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.sglang.draft_layers: " + val);
        }
        return Status::OK();
    }
    if (key == "model.sglang.draft_kv_dtype") {
        modelConfig.sglang.draftKvDtype = val;
        return Status::OK();
    }
    if (key == "model.sglang.swa_bounded_replay") {
        if (!ParseBool(val, modelConfig.sglang.swaBoundedReplay)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "invalid model.sglang.swa_bounded_replay: " + val);
        }
        return Status::OK();
    }

    return Status::Error(StatusCode::INVALID_ARGUMENT,
                         "unrecognized model configuration key: " + std::string(key));
}

Status ValidateParsedModelConfig(InferenceEngine engine, const KvModelConfig& modelConfig,
                                 const ModelConfigParseTracker& tracker)
{
    if (!tracker.anyModelKey) { return Status::OK(); }
    if (!modelConfig.Enabled()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.name is required when model.* configuration keys are set");
    }
    if (engine == InferenceEngine::VLLM_ASCEND && tracker.anySglangKey) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.sglang.* keys cannot be set when inference.engine=vllm_ascend");
    }
    if (engine == InferenceEngine::SGLANG && tracker.anyVllmKey) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.vllm.* keys cannot be set when inference.engine=sglang");
    }
    if (engine != InferenceEngine::VLLM_ASCEND && engine != InferenceEngine::SGLANG) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model.* layout configuration requires inference.engine=vllm_ascend "
                             "or sglang");
    }
    return Status::OK();
}

Status ParseNamespaceValueSizes(const std::string& value,
                                std::unordered_map<std::string, std::size_t>& outSizes,
                                std::vector<std::string>* outOrder)
{
    std::size_t start = 0;
    while (start <= value.size()) {
        const std::size_t comma = value.find(',', start);
        const std::string entry = TrimConfigValue(
            comma == std::string::npos ? value.substr(start) : value.substr(start, comma - start));
        if (!entry.empty()) {
            const std::size_t colon = entry.rfind(':');
            const std::string namespaceName = colon == std::string::npos
                                                  ? std::string{}
                                                  : TrimConfigValue(entry.substr(0, colon));
            const std::string sizeStr = colon == std::string::npos
                                            ? std::string{}
                                            : TrimConfigValue(entry.substr(colon + 1));
            std::size_t bytes = 0;
            if (namespaceName.empty() || !ParseInteger(sizeStr, bytes) || bytes == 0) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "invalid namespace size: " + entry);
            }
            if (!outSizes.emplace(namespaceName, bytes).second) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "duplicate namespace: " + namespaceName);
            }
            if (outOrder != nullptr) { outOrder->push_back(namespaceName); }
        }
        if (comma == std::string::npos) { break; }
        start = comma + 1;
    }
    return Status::OK();
}

}  // namespace

Status ReadKvClientConfigFile(const std::string& configPath, KvClientConfig& outConfig,
                              const KvClientConfigFieldHandler& handleField,
                              std::vector<std::string>* outManualOrder)
{
    std::ifstream file(configPath);
    if (!file.is_open()) {
        return Status::Error(StatusCode::NOT_FOUND, "failed to open config file: " + configPath);
    }

    outConfig = KvClientConfig{};
    if (outManualOrder != nullptr) { outManualOrder->clear(); }
    ModelConfigParseTracker tracker;

    std::string line;
    while (std::getline(file, line)) {
        const std::string trimmed = TrimConfigValue(line);
        if (trimmed.empty() || trimmed[0] == '#') { continue; }
        const std::size_t eq = trimmed.find('=');
        if (eq == std::string::npos) { continue; }
        const std::string key = TrimConfigValue(trimmed.substr(0, eq));
        const std::string val = TrimConfigValue(trimmed.substr(eq + 1));

        if (key == "inference.engine") {
            if (val == "vllm_ascend") {
                outConfig.keyResolution.engine = InferenceEngine::VLLM_ASCEND;
            } else if (val == "sglang") {
                outConfig.keyResolution.engine = InferenceEngine::SGLANG;
            } else {
                outConfig.keyResolution.engine = InferenceEngine::GENERIC;
                if (val != "generic" && handleField) { handleField(key, val); }
            }
            continue;
        }
        if (key == "client.offset_alignment") {
            if (!ParseInteger(val, outConfig.offsetAlignmentBytes) ||
                outConfig.offsetAlignmentBytes < 0) {
                return Status::Error(StatusCode::INVALID_ARGUMENT,
                                     "invalid client.offset_alignment: " + val);
            }
            continue;
        }
        if (key == "client.namespace_value_sizes") {
            auto status =
                ParseNamespaceValueSizes(val, outConfig.namespaceValueSizes, outManualOrder);
            if (!status.ok()) { return status; }
            continue;
        }

        bool handled = false;
        auto status = TryParseModelConfigKey(key, val, outConfig.modelConfig, tracker, handled);
        if (!status.ok()) { return status; }
        if (!handled && handleField) { handleField(key, val); }
    }

    return ValidateParsedModelConfig(outConfig.keyResolution.engine, outConfig.modelConfig,
                                     tracker);
}

}  // namespace kv
