#!/usr/bin/env bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Compute ASU 'namespace:value_size' mappings from a KVClient config file.
# stdout strictly prints '<namespace>:<value_size>' lines; errors go to stderr.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

find_tool_binary() {
    if [[ -n "${KV_NS_SIZE_TOOL:-}" && -x "${KV_NS_SIZE_TOOL}" ]]; then
        echo "${KV_NS_SIZE_TOOL}"
        return 0
    fi
    local candidates=(
        "${SCRIPT_DIR}/kv_ns_size_tool"
        "${SCRIPT_DIR}/../src/kv_ns_size_tool"
        "${SCRIPT_DIR}/../bin/kv_ns_size_tool"
        "${SCRIPT_DIR}/../build/src/kv_ns_size_tool"
        "${SCRIPT_DIR}/../build/kv_semantics/src/kv_ns_size_tool"
        "${SCRIPT_DIR}/../../build/kv_semantics/src/kv_ns_size_tool"
    )
    if [[ -n "${SDK_BUILD:-}" ]]; then
        candidates+=("${SDK_BUILD}/src/kv_ns_size_tool")
    fi
    if [[ -n "${KVCLIENT_BUILD_DIR:-}" ]]; then
        candidates+=("${KVCLIENT_BUILD_DIR}/src/kv_ns_size_tool")
    fi
    for candidate in "${candidates[@]}"; do
        if [[ -x "${candidate}" ]]; then
            echo "${candidate}"
            return 0
        fi
    done
    if command -v kv_ns_size_tool >/dev/null 2>&1; then
        command -v kv_ns_size_tool
        return 0
    fi
    return 1
}

TOOL_BIN="$(find_tool_binary)" || {
    echo "Error: kv_ns_size_tool binary not found near ${SCRIPT_DIR}" >&2
    exit 127
}

exec "${TOOL_BIN}" "$@"
