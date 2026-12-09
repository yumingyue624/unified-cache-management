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
#include "model_spec_loader.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string_view>
#include <unordered_set>
#include <utility>

#if defined(__linux__) || defined(__unix__)
#include <dlfcn.h>
#endif

namespace kv {
namespace {

std::string AsciiToLower(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

// Self-contained minimal JSON AST for model-configs.json (zero external dependencies).
struct JsonValue {
    enum class Type { NULL_VALUE, BOOL, UINT, STRING, ARRAY, OBJECT };

    Type type{Type::NULL_VALUE};
    bool boolVal{false};
    std::uint64_t uintVal{0};
    std::string strVal;
    std::vector<JsonValue> arrayVal;
    std::map<std::string, JsonValue> objectVal;
};

class JsonParser {
public:
    explicit JsonParser(std::string_view input) : input_(input) {}

    Status Parse(JsonValue& out)
    {
        SkipWhitespace();
        auto status = ParseValue(out);
        if (!status.ok()) { return status; }
        SkipWhitespace();
        if (pos_ != input_.size()) {
            return Error("unexpected trailing characters in JSON");
        }
        return Status::OK();
    }

private:
    Status Error(const std::string& detail) const
    {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model-configs.json parse error at offset " + std::to_string(pos_) +
                                 ": " + detail);
    }

    void SkipWhitespace()
    {
        while (pos_ < input_.size() &&
               std::isspace(static_cast<unsigned char>(input_[pos_])) != 0) {
            ++pos_;
        }
    }

    bool Consume(char expected)
    {
        if (pos_ < input_.size() && input_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    Status ParseValue(JsonValue& out)
    {
        SkipWhitespace();
        if (pos_ >= input_.size()) { return Error("unexpected end of input"); }
        const char ch = input_[pos_];
        if (ch == '{') { return ParseObject(out); }
        if (ch == '[') { return ParseArray(out); }
        if (ch == '"') {
            out = JsonValue{};
            out.type = JsonValue::Type::STRING;
            return ParseString(out.strVal);
        }
        if (ch == 't' && input_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out = JsonValue{};
            out.type = JsonValue::Type::BOOL;
            out.boolVal = true;
            return Status::OK();
        }
        if (ch == 'f' && input_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out = JsonValue{};
            out.type = JsonValue::Type::BOOL;
            out.boolVal = false;
            return Status::OK();
        }
        if (ch == 'n' && input_.substr(pos_, 4) == "null") {
            pos_ += 4;
            out = JsonValue{};
            out.type = JsonValue::Type::NULL_VALUE;
            return Status::OK();
        }
        if (std::isdigit(static_cast<unsigned char>(ch)) != 0) {
            return ParseUint(out);
        }
        return Error(std::string("unexpected token starting with '") + ch + "'");
    }

    Status ParseString(std::string& out)
    {
        if (!Consume('"')) { return Error("expected '\"'"); }
        out.clear();
        while (pos_ < input_.size()) {
            const char ch = input_[pos_++];
            if (ch == '"') { return Status::OK(); }
            if (ch == '\\') {
                if (pos_ >= input_.size()) { return Error("unterminated escape sequence"); }
                const char esc = input_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: return Error("unsupported escape sequence");
                }
                continue;
            }
            out.push_back(ch);
        }
        return Error("unterminated string literal");
    }

    Status ParseUint(JsonValue& out)
    {
        const std::size_t start = pos_;
        while (pos_ < input_.size() &&
               std::isdigit(static_cast<unsigned char>(input_[pos_])) != 0) {
            ++pos_;
        }
        if (pos_ == start) { return Error("expected unsigned integer"); }
        if (pos_ < input_.size() &&
            (input_[pos_] == '.' || input_[pos_] == 'e' || input_[pos_] == 'E')) {
            return Error("floating-point values are not supported in model-configs.json");
        }
        std::uint64_t parsed = 0;
        const auto* beginPtr = input_.data() + start;
        const auto* endPtr = input_.data() + pos_;
        const auto [rest, err] = std::from_chars(beginPtr, endPtr, parsed);
        if (err != std::errc{} || rest != endPtr) {
            return Error("integer out of range");
        }
        out = JsonValue{};
        out.type = JsonValue::Type::UINT;
        out.uintVal = parsed;
        return Status::OK();
    }

    Status ParseArray(JsonValue& out)
    {
        if (!Consume('[')) { return Error("expected '['"); }
        out = JsonValue{};
        out.type = JsonValue::Type::ARRAY;
        SkipWhitespace();
        if (Consume(']')) { return Status::OK(); }
        while (true) {
            JsonValue elem;
            auto status = ParseValue(elem);
            if (!status.ok()) { return status; }
            out.arrayVal.emplace_back(std::move(elem));
            SkipWhitespace();
            if (Consume(']')) { return Status::OK(); }
            if (!Consume(',')) { return Error("expected ',' or ']' in array"); }
        }
    }

    Status ParseObject(JsonValue& out)
    {
        if (!Consume('{')) { return Error("expected '{'"); }
        out = JsonValue{};
        out.type = JsonValue::Type::OBJECT;
        SkipWhitespace();
        if (Consume('}')) { return Status::OK(); }
        while (true) {
            SkipWhitespace();
            std::string key;
            auto status = ParseString(key);
            if (!status.ok()) { return status; }
            SkipWhitespace();
            if (!Consume(':')) { return Error("expected ':' after object key"); }
            JsonValue val;
            status = ParseValue(val);
            if (!status.ok()) { return status; }
            if (!out.objectVal.emplace(std::move(key), std::move(val)).second) {
                return Error("duplicate object key");
            }
            SkipWhitespace();
            if (Consume('}')) { return Status::OK(); }
            if (!Consume(',')) { return Error("expected ',' or '}' in object"); }
        }
    }

    std::string_view input_;
    std::size_t pos_{0};
};

Status ExtractOptionalBool(const std::map<std::string, JsonValue>& obj,
                           const std::string& key, bool& out)
{
    const auto it = obj.find(key);
    if (it == obj.end()) { return Status::OK(); }
    if (it->second.type != JsonValue::Type::BOOL) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "field '" + key + "' must be a boolean in model-configs.json");
    }
    out = it->second.boolVal;
    return Status::OK();
}

Status ExtractOptionalUint32(const std::map<std::string, JsonValue>& obj,
                             const std::string& key, std::uint32_t& out)
{
    const auto it = obj.find(key);
    if (it == obj.end()) { return Status::OK(); }
    if (it->second.type != JsonValue::Type::UINT ||
        it->second.uintVal > std::numeric_limits<std::uint32_t>::max()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "field '" + key + "' must be a uint32 in model-configs.json");
    }
    out = static_cast<std::uint32_t>(it->second.uintVal);
    return Status::OK();
}

Status ExtractOptionalUint32Array(const std::map<std::string, JsonValue>& obj,
                                  const std::string& key, std::vector<std::uint32_t>& out)
{
    const auto it = obj.find(key);
    if (it == obj.end()) { return Status::OK(); }
    if (it->second.type != JsonValue::Type::ARRAY) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "field '" + key + "' must be a uint32 array in model-configs.json");
    }
    out.clear();
    out.reserve(it->second.arrayVal.size());
    for (const auto& elem : it->second.arrayVal) {
        if (elem.type != JsonValue::Type::UINT ||
            elem.uintVal > std::numeric_limits<std::uint32_t>::max()) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "array '" + key + "' contains non-uint32 element");
        }
        out.push_back(static_cast<std::uint32_t>(elem.uintVal));
    }
    return Status::OK();
}

Status ParseEngineCapability(const std::string& modelName, const std::string& engineName,
                             std::uint32_t numHiddenLayers, const JsonValue& node,
                             EngineCapabilitySpec& outSpec)
{
    if (node.type != JsonValue::Type::OBJECT) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "engine entry '" + engineName + "' for model '" + modelName +
                                 "' must be an object");
    }
    outSpec = EngineCapabilitySpec{};
    auto status =
        ExtractOptionalBool(node.objectVal, "supports_layerwise", outSpec.supportsLayerwise);
    if (!status.ok()) { return status; }
    status = ExtractOptionalBool(node.objectVal, "supports_direct_linker",
                                 outSpec.supportsDirectLinker);
    if (!status.ok()) { return status; }
    status = ExtractOptionalUint32Array(node.objectVal, "indexer_layer_indices",
                                         outSpec.indexerLayerIndices);
    if (!status.ok()) { return status; }
    std::unordered_set<std::uint32_t> seen;
    seen.reserve(outSpec.indexerLayerIndices.size());
    for (const std::uint32_t layer : outSpec.indexerLayerIndices) {
        if (layer >= numHiddenLayers) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "indexer_layer_indices contains out-of-range layer " +
                                     std::to_string(layer) + " for model '" + modelName + "'");
        }
        if (!seen.insert(layer).second) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "indexer_layer_indices contains duplicate layer " +
                                     std::to_string(layer) + " for model '" + modelName + "'");
        }
    }
    return Status::OK();
}

Status ParseModelEntry(const std::string& rawName, const JsonValue& node,
                       ModelGeometrySpec& outSpec)
{
    if (node.type != JsonValue::Type::OBJECT) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model entry '" + rawName + "' must be a JSON object");
    }
    outSpec = ModelGeometrySpec{};
    outSpec.name = AsciiToLower(rawName);

    const auto archIt = node.objectVal.find("arch");
    if (archIt == node.objectVal.end() || archIt->second.type != JsonValue::Type::STRING ||
        archIt->second.strVal.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model '" + rawName + "' requires a non-empty string 'arch'");
    }
    outSpec.arch = AsciiToLower(archIt->second.strVal);

    auto status =
        ExtractOptionalUint32(node.objectVal, "num_hidden_layers", outSpec.numHiddenLayers);
    if (!status.ok()) { return status; }
    if (outSpec.numHiddenLayers == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model '" + rawName + "' requires num_hidden_layers > 0");
    }
    status = ExtractOptionalUint32(node.objectVal, "num_nextn_predict_layers",
                                   outSpec.numNextnPredictLayers);
    if (!status.ok()) { return status; }
    status = ExtractOptionalUint32(node.objectVal, "kv_lora_rank", outSpec.kvLoraRank);
    if (!status.ok()) { return status; }
    status = ExtractOptionalUint32(node.objectVal, "qk_rope_head_dim", outSpec.qkRopeHeadDim);
    if (!status.ok()) { return status; }
    status = ExtractOptionalUint32(node.objectVal, "index_head_dim", outSpec.indexHeadDim);
    if (!status.ok()) { return status; }
    status = ExtractOptionalUint32(node.objectVal, "index_kpool", outSpec.indexKpool);
    if (!status.ok()) { return status; }
    status =
        ExtractOptionalUint32(node.objectVal, "num_key_value_heads", outSpec.numKeyValueHeads);
    if (!status.ok()) { return status; }
    status = ExtractOptionalUint32(node.objectVal, "head_dim", outSpec.headDim);
    if (!status.ok()) { return status; }
    status = ExtractOptionalUint32(node.objectVal, "sliding_window", outSpec.slidingWindow);
    if (!status.ok()) { return status; }
    status = ExtractOptionalUint32(node.objectVal, "linear_num_heads", outSpec.linearNumHeads);
    if (!status.ok()) { return status; }
    status = ExtractOptionalUint32(node.objectVal, "linear_head_dim", outSpec.linearHeadDim);
    if (!status.ok()) { return status; }
    status =
        ExtractOptionalUint32(node.objectVal, "linear_conv_kernel_dim", outSpec.linearConvKernelDim);
    if (!status.ok()) { return status; }
    status =
        ExtractOptionalUint32Array(node.objectVal, "full_attn_layer_ids", outSpec.fullAttnLayerIds);
    if (!status.ok()) { return status; }
    status = ExtractOptionalUint32Array(node.objectVal, "linear_layer_ids", outSpec.linearLayerIds);
    if (!status.ok()) { return status; }
    if (!outSpec.fullAttnLayerIds.empty() || !outSpec.linearLayerIds.empty()) {
        std::unordered_set<std::uint32_t> seenLayers;
        seenLayers.reserve(outSpec.fullAttnLayerIds.size() + outSpec.linearLayerIds.size());
        auto validateLayerList = [&](const std::vector<std::uint32_t>& layers,
                                     const char* fieldName) -> Status {
            for (const std::uint32_t layer : layers) {
                if (layer >= outSpec.numHiddenLayers) {
                    return Status::Error(StatusCode::INVALID_ARGUMENT,
                                         std::string(fieldName) + " contains out-of-range layer " +
                                             std::to_string(layer) + " for model '" + rawName +
                                             "'");
                }
                if (!seenLayers.insert(layer).second) {
                    return Status::Error(StatusCode::INVALID_ARGUMENT,
                                         std::string(fieldName) +
                                             " contains duplicate or overlapping layer " +
                                             std::to_string(layer) + " for model '" + rawName +
                                             "'");
                }
            }
            return Status::OK();
        };
        status = validateLayerList(outSpec.fullAttnLayerIds, "full_attn_layer_ids");
        if (!status.ok()) { return status; }
        status = validateLayerList(outSpec.linearLayerIds, "linear_layer_ids");
        if (!status.ok()) { return status; }
        if (seenLayers.size() != outSpec.numHiddenLayers) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "full_attn_layer_ids and linear_layer_ids must partition all num_hidden_layers "
                "for model '" +
                    rawName + "'");
        }
    }
    status = ExtractOptionalUint32Array(node.objectVal, "compress_ratios", outSpec.compressRatios);
    if (!status.ok()) { return status; }
    status =
        ExtractOptionalUint32Array(node.objectVal, "kv_source_layer_ids", outSpec.kvSourceLayerIds);
    if (!status.ok()) { return status; }
    std::unordered_set<std::uint32_t> kvSourceSet;
    kvSourceSet.reserve(outSpec.kvSourceLayerIds.size());
    for (const std::uint32_t layer : outSpec.kvSourceLayerIds) {
        if (layer >= outSpec.numHiddenLayers) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "kv_source_layer_ids contains out-of-range layer " +
                                     std::to_string(layer) + " for model '" + rawName + "'");
        }
        if (!kvSourceSet.insert(layer).second) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "kv_source_layer_ids contains duplicate layer " +
                                     std::to_string(layer) + " for model '" + rawName + "'");
        }
        if (!outSpec.compressRatios.empty() &&
            (layer >= outSpec.compressRatios.size() || outSpec.compressRatios[layer] == 0)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "kv_source_layer_id " + std::to_string(layer) +
                                     " must have compress_ratio > 0 for model '" + rawName + "'");
        }
    }
    if (node.objectVal.find("candidate_source_layer_id") != node.objectVal.end()) {
        std::uint32_t candidateLayer = 0;
        status =
            ExtractOptionalUint32(node.objectVal, "candidate_source_layer_id", candidateLayer);
        if (!status.ok()) { return status; }
        if (candidateLayer >= outSpec.numHiddenLayers) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "candidate_source_layer_id out of range for model '" + rawName +
                                     "'");
        }
        if (!kvSourceSet.empty() && kvSourceSet.find(candidateLayer) == kvSourceSet.end()) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "candidate_source_layer_id " + std::to_string(candidateLayer) +
                                     " must be listed in kv_source_layer_ids for model '" +
                                     rawName + "'");
        }
        outSpec.candidateSourceLayerId = candidateLayer;
    }

    const auto enginesIt = node.objectVal.find("engines");
    if (enginesIt == node.objectVal.end() || enginesIt->second.type != JsonValue::Type::OBJECT ||
        enginesIt->second.objectVal.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model '" + rawName + "' must declare a non-empty 'engines' object");
    }
    for (const auto& [engineKey, engineNode] : enginesIt->second.objectVal) {
        EngineCapabilitySpec engineSpec;
        status = ParseEngineCapability(rawName, engineKey, outSpec.numHiddenLayers, engineNode,
                                       engineSpec);
        if (!status.ok()) { return status; }
        const std::string normalizedKey = AsciiToLower(engineKey);
        if (!outSpec.engines.emplace(normalizedKey, std::move(engineSpec)).second) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "duplicate engine key '" + engineKey + "' for model '" + rawName +
                                     "'");
        }
    }
    return Status::OK();
}

Status EngineToKey(InferenceEngine engine, std::string& outEngineKey)
{
    switch (engine) {
        case InferenceEngine::VLLM_ASCEND: outEngineKey = "vllm_ascend"; return Status::OK();
        case InferenceEngine::SGLANG: outEngineKey = "sglang"; return Status::OK();
        default:
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "model offset mapping requires inference.engine=vllm_ascend or sglang");
    }
}

Status ValidateEngineCapabilities(InferenceEngine engine, const KvModelConfig& modelConfig,
                                  const EngineCapabilitySpec& engineSpec)
{
    if (engine == InferenceEngine::VLLM_ASCEND) {
        if (modelConfig.vllm.useLayerwise && !engineSpec.supportsLayerwise) {
            return Status::Error(StatusCode::UNSUPPORTED,
                                 "model '" + modelConfig.name +
                                     "' does not support vllm_ascend layerwise "
                                     "(set model.vllm.use_layerwise=false for bulk mode)");
        }
        return Status::OK();
    }
    if (engine == InferenceEngine::SGLANG) {
        if (!modelConfig.sglang.useDirectLinker) {
            return Status::Error(
                StatusCode::UNSUPPORTED,
                "sglang model offset mapping currently requires "
                "model.sglang.use_direct_linker=true");
        }
        if (!engineSpec.supportsDirectLinker) {
            return Status::Error(StatusCode::UNSUPPORTED,
                                 "model '" + modelConfig.name +
                                     "' does not support sglang direct_linker");
        }
        return Status::OK();
    }
    return Status::Error(StatusCode::INVALID_ARGUMENT, "unsupported inference engine");
}

}  // namespace

Status ResolveDefaultModelConfigsPath(std::string& outPath)
{
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates;

#if defined(__linux__) || defined(__unix__)
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&ResolveDefaultModelConfigsPath), &info) != 0 &&
        info.dli_fname != nullptr && info.dli_fname[0] != '\0') {
        const fs::path libDir = fs::path(info.dli_fname).parent_path();
        candidates.push_back(libDir / "config" / "model-configs.json");
        candidates.push_back(libDir / ".." / "config" / "model-configs.json");
        candidates.push_back(libDir / ".." / ".." / "kv_semantics" / "config" /
                             "model-configs.json");
    }
#endif

#ifdef KV_LAYOUT_DEFAULT_MODEL_CONFIGS_PATH
    candidates.emplace_back(KV_LAYOUT_DEFAULT_MODEL_CONFIGS_PATH);
#endif

    for (const auto& candidate : candidates) {
        std::error_code ec;
        if (fs::is_regular_file(candidate, ec) && !ec) {
            const fs::path canonical = fs::weakly_canonical(candidate, ec);
            outPath = ec ? candidate.string() : canonical.string();
            return Status::OK();
        }
    }

    return Status::Error(StatusCode::NOT_FOUND,
                         "packaged config/model-configs.json not found relative to libkv_layout");
}

Status LoadModelSpecsFromFile(const std::string& filePath, ModelSpecRegistry& registry)
{
    std::ifstream file(filePath);
    if (!file.is_open()) {
        return Status::Error(StatusCode::NOT_FOUND,
                             "failed to open model specs file: " + filePath);
    }
    std::ostringstream buffer;
    buffer << file.rdbuf();
    const std::string content = buffer.str();

    JsonValue root;
    JsonParser parser(content);
    auto status = parser.Parse(root);
    if (!status.ok()) { return status; }
    if (root.type != JsonValue::Type::OBJECT) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "model-configs.json root must be a JSON object");
    }

    ModelSpecRegistry parsed;
    for (const auto& [modelName, modelNode] : root.objectVal) {
        ModelGeometrySpec spec;
        status = ParseModelEntry(modelName, modelNode, spec);
        if (!status.ok()) { return status; }
        if (!parsed.emplace(spec.name, std::move(spec)).second) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "duplicate model name in model-configs.json: " + modelName);
        }
    }
    registry = std::move(parsed);
    return Status::OK();
}

Status ResolveModelSpec(InferenceEngine engine, const KvModelConfig& modelConfig,
                        ModelGeometrySpec& outSpec, EngineCapabilitySpec& outEngineSpec,
                        const std::string& specsFileOverride)
{
    if (!modelConfig.Enabled()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "model.name is required");
    }

    std::string engineKey;
    auto status = EngineToKey(engine, engineKey);
    if (!status.ok()) { return status; }

    std::string specsPath = specsFileOverride;
    if (specsPath.empty()) {
        status = ResolveDefaultModelConfigsPath(specsPath);
        if (!status.ok()) { return status; }
    }

    ModelSpecRegistry registry;
    status = LoadModelSpecsFromFile(specsPath, registry);
    if (!status.ok()) { return status; }

    const std::string normalizedName = AsciiToLower(modelConfig.name);
    const auto specIt = registry.find(normalizedName);
    if (specIt == registry.end()) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "model '" + modelConfig.name +
                                 "' is not in the whitelisted config/model-configs.json");
    }

    const auto engineIt = specIt->second.engines.find(engineKey);
    if (engineIt == specIt->second.engines.end()) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "engine '" + engineKey + "' is not supported for model '" +
                                 modelConfig.name + "'");
    }

    status = ValidateEngineCapabilities(engine, modelConfig, engineIt->second);
    if (!status.ok()) { return status; }

    outSpec = specIt->second;
    outEngineSpec = engineIt->second;
    return Status::OK();
}

}  // namespace kv
