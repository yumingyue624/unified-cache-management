#!/usr/bin/env bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Compute ASU 'namespace:value_size' mappings from a KVClient config file.
# stdout strictly prints '<namespace>:<value_size>' lines; errors go to stderr.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

find_tool_binary() {
    local candidates=(
        "${SCRIPT_DIR}/kv_ns_size_tool"
        "${SCRIPT_DIR}/../src/kv_ns_size_tool"
        "${SCRIPT_DIR}/../bin/kv_ns_size_tool"
        "${SCRIPT_DIR}/../build/src/kv_ns_size_tool"
        "${SCRIPT_DIR}/../build/kv_semantics/src/kv_ns_size_tool"
        "${SCRIPT_DIR}/../../build/kv_semantics/src/kv_ns_size_tool"
    )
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
