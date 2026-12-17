/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
#include <memory>
#include <unordered_map>
#include <vector>
#include "kv_offset_map.h"
#include "task_context.h"
#include "task_manager_base.h"

namespace kv {

class ClientTaskManager : public TaskManagerBase<ClientTask, ClientTaskState> {
public:
    ClientTaskManager() : TaskManagerBase(ClientTaskState::PENDING, "client") {}

    bool Check(TaskId taskId);
    Status Wait(TaskId taskId, std::uint64_t waitTimeoutMs, TaskResult& result);
    Status Drain(std::uint64_t waitTimeoutMs);
    Status Process(const ClientTaskPtr& task);
    // Both tables must outlive the worker and remain stable until ResetOffsets().
    void ConfigureOffsets(const KvClientConfig& config,
                          const std::unordered_map<std::uint32_t, std::size_t>& valueSizes,
                          const std::unordered_map<std::uint32_t, NamespaceOffsetMap>& offsetMaps);
    void ResetOffsets();

    static void CompleteWithError(const ClientTaskPtr& task, const Status& status);
    static void CompleteTransportTask(const ClientTaskPtr& task, std::size_t transportTaskIndex,
                                      TaskResult result);
    static void CompleteUndispatchedTransportTasks(const ClientTaskPtr& task,
                                                   std::size_t firstTransportTaskIndex,
                                                   const Status& dispatchStatus);
    static void Finalize(const ClientTaskPtr& task);

private:
    struct CursorKey {
        std::uint32_t gnsid;
        BinaryKey keyBytes;

        bool operator==(const CursorKey& other) const
        {
            return gnsid == other.gnsid && keyBytes == other.keyBytes;
        }
    };

    struct CursorKeyHash {
        std::size_t operator()(const CursorKey& key) const;
    };

    struct OffsetCursor {
        std::uint64_t rawEnd{0};
        std::uint64_t asuEnd{0};
    };

    struct MappedSlice {
        std::uint32_t rawOffset;
        std::uint32_t length;
        std::uint32_t asuOffset;
    };

    struct CursorUpdate {
        OffsetCursor offset;
        std::vector<MappedSlice> slices;
        bool complete{false};
    };

    using CursorMap = std::unordered_map<CursorKey, OffsetCursor, CursorKeyHash>;
    using CursorUpdates = std::unordered_map<CursorKey, CursorUpdate, CursorKeyHash>;

    Status AlignOffsets(ClientTask& task, CursorMap& cursors, CursorUpdates& updates, bool load);
    Status AlignWithOffsetMap(std::vector<ResolvedKVBuffer>& entries) const;
    Status AlignFixedOffsets(std::vector<ResolvedKVBuffer>& entries) const;
    Status AlignOrderedSlice(ResolvedKVBuffer& entry, std::size_t objectSize, CursorUpdate& update,
                             bool load) const;

    int offsetAlignmentBytes_{kAlignmentBytes};
    InferenceEngine engine_{InferenceEngine::GENERIC};
    const std::unordered_map<std::uint32_t, std::size_t>* valueSizes_{nullptr};
    const std::unordered_map<std::uint32_t, NamespaceOffsetMap>* offsetMaps_{nullptr};
    // These maps are only touched by the client worker after initialization.
    CursorMap readCursors_;
    CursorMap writeCursors_;

    static Status BuildTransportTasks(const ClientTaskPtr& task);
    static Status DispatchTask(const ClientTaskPtr& task, std::size_t& dispatched);
    static Status BuildResult(const ClientTaskPtr& task, TaskResult& result);
    static Status WaitContext(const ClientTaskPtr& task, std::uint64_t waitTimeoutMs,
                              TaskResult& result);
};

}  // namespace kv
