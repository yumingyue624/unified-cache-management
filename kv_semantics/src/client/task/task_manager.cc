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
#include "task_manager.h"
#include <algorithm>
#include <chrono>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include "kv_client_impl.h"
#include "kv_metrics/metrics.h"
#include "logger.h"
#include "router/router.h"

namespace kv {

namespace {

constexpr std::uint64_t kMaxIoOffset = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint64_t kMaxIoLength = 0xffffff;

std::uint64_t AlignOffset(std::uint64_t offset, std::uint64_t alignment)
{
    return (offset + alignment - 1) / alignment * alignment;
}

const char* AsuOpTypeName(AsuOpType opType)
{
    switch (opType) {
        case AsuOpType::QUERY: return "query";
        case AsuOpType::LOAD: return "load";
        case AsuOpType::STORE: return "store";
        case AsuOpType::BATCH_LOAD: return "batch_load";
        case AsuOpType::BATCH_STORE: return "batch_store";
        case AsuOpType::DELETE: return "delete";
        case AsuOpType::KEEP_ALIVE: return "keep_alive";
        default: return "unknown";
    }
}

std::vector<kv::Key> ToRouterKeys(const std::vector<ResolvedCacheKey>& keys)
{
    std::vector<kv::Key> routerKeys;
    routerKeys.reserve(keys.size());
    for (const auto& key : keys) { routerKeys.emplace_back(std::string(CacheKeyView(key))); }
    return routerKeys;
}

std::vector<kv::Key> ExtractEntryKeys(const std::vector<ResolvedKVBuffer>& entries)
{
    std::vector<kv::Key> keys;
    keys.reserve(entries.size());
    for (const auto& entry : entries) { keys.emplace_back(std::string(CacheKeyView(entry.key))); }
    return keys;
}

std::uint32_t GetTargetNamespaceId(NodeId nodeId, std::uint32_t gnsid) { return gnsid; }

Status AddContext(Status status, const std::string& context)
{
    if (context.empty()) { return status; }
    if (status.message.empty()) {
        status.message = context;
    } else {
        status.message += ", " + context;
    }
    return status;
}

void RecordClientTaskCompletion(ClientTask& task)
{
    if (task.completionMetricRecorded.exchange(true, std::memory_order_acq_rel) ||
        task.enqueuedAt == std::chrono::steady_clock::time_point{}) {
        return;
    }
    metrics::UpdateStats(
        KV_METRIC("kv_client_task_e2e_duration_seconds"),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - task.submittedAt).count());
}

}  // namespace

bool ClientTask::Done() const
{
    return state.load(std::memory_order_acquire) == ClientTaskState::COMPLETED;
}

bool ClientTask::AllTransportTasksCompleted() const
{
    return remainingTransportTasks.load(std::memory_order_acquire) == 0;
}

bool ClientTaskManager::Check(TaskId taskId)
{
    auto task = Get(taskId);
    return !task || task->Done();
}

Status ClientTaskManager::Wait(TaskId taskId, std::uint64_t waitTimeoutMs, TaskResult& result)
{
    auto task = Get(taskId);
    if (!task) { return Status::Error(StatusCode::TASK_NOT_FOUND, "task not found"); }

    auto status = WaitContext(task, waitTimeoutMs, result);
    (void)Remove(taskId);
    return status;
}

Status ClientTaskManager::Drain(std::uint64_t waitTimeoutMs)
{
    Status finalStatus = Status::OK();
    for (const auto& task : GetAll()) {
        if (!task) { continue; }

        if (!task->Done()) {
            TaskResult result;
            auto status = WaitContext(task, waitTimeoutMs, result);
            if (!status.ok() && finalStatus.ok()) { finalStatus = status; }
        }
        (void)Remove(task->taskId);
    }
    return finalStatus;
}

std::size_t ClientTaskManager::CursorKeyHash::operator()(const CursorKey& key) const
{
    const std::string_view bytes{reinterpret_cast<const char*>(key.keyBytes.data()),
                                 key.keyBytes.size()};
    const auto hash = std::hash<std::string_view>{}(bytes);
    return hash ^ (key.gnsid + 0x9e3779b9U + (hash << 6) + (hash >> 2));
}

Status ClientTaskManager::ConfigureOffsets(
    const KvClientConfig& config, const std::unordered_map<std::uint32_t, std::size_t>& valueSizes,
    const std::unordered_map<std::uint32_t, NamespaceOffsetMap>* offsetMaps)
{
    if (config.offsetAlignmentBytes < 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "offset alignment cannot be negative");
    }
    offsetAlignmentBytes_ = config.offsetAlignmentBytes;
    engine_ = config.keyResolution.engine;
    valueSizes_ = &valueSizes;
    offsetMaps_ = offsetMaps;
    return Status::OK();
}

void ClientTaskManager::ResetOffsets()
{
    readCursors_.clear();
    writeCursors_.clear();
    offsetMaps_ = nullptr;
}

Status ClientTaskManager::AlignOrderedSlice(ResolvedKVBuffer& entry, std::size_t objectSize,
                                            CursorUpdate& update, bool load) const
{
    const auto rawOffset = entry.offset;
    const auto length = entry.buffer.region.size;
    auto& cursor = update.offset;
    if (rawOffset != cursor.rawEnd || update.complete) {
        if (load) {
            const auto it = std::lower_bound(
                update.slices.begin(), update.slices.end(), rawOffset,
                [](const MappedSlice& slice, auto offset) { return slice.rawOffset < offset; });
            if (it != update.slices.end() && it->rawOffset == rawOffset && it->length == length) {
                entry.offset = it->asuOffset;
                return Status::OK();
            }
        }
        return Status::Error(StatusCode::INVALID_ARGUMENT, "non-consecutive ordered slice offset");
    }

    const auto asuOffset = AlignOffset(cursor.asuEnd, offsetAlignmentBytes_);
    if (asuOffset > kMaxIoOffset || asuOffset + length > objectSize) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "aligned slice exceeds object size or offset limit");
    }
    entry.offset = static_cast<std::uint32_t>(asuOffset);
    cursor.rawEnd += length;
    cursor.asuEnd = asuOffset + length;
    update.complete = cursor.asuEnd == objectSize;
    if (load) {
        update.slices.push_back({rawOffset, static_cast<std::uint32_t>(length), entry.offset});
    }
    return Status::OK();
}

Status ClientTaskManager::AlignFixedOffsets(std::vector<ResolvedKVBuffer>& entries) const
{
    // SGLang sends equal-length slices for each object, so the slice length is the raw stride.
    for (auto& entry : entries) {
        const auto length = entry.buffer.region.size;
        if (length == 0 || length > kMaxIoLength || entry.offset % length != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid fixed slice range");
        }
        const auto asuOffset = entry.offset / length * AlignOffset(length, offsetAlignmentBytes_);
        if (asuOffset > kMaxIoOffset) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "aligned offset exceeds offset limit");
        }
        entry.offset = static_cast<std::uint32_t>(asuOffset);
    }
    return Status::OK();
}

Status ClientTaskManager::AlignWithOffsetMap(std::vector<ResolvedKVBuffer>& entries) const
{
    if (offsetMaps_ == nullptr) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "offset maps are not configured");
    }
    std::uint32_t lastGnsid = 0;
    bool hasCachedGnsid = false;
    const NamespaceOffsetMap* activeMap = nullptr;
    std::size_t passthroughLimit = 0;

    for (auto& entry : entries) {
        if (!hasCachedGnsid || entry.key.gnsid != lastGnsid) {
            lastGnsid = entry.key.gnsid;
            hasCachedGnsid = true;
            activeMap = nullptr;
            passthroughLimit = 0;
            if (const auto nsIt = offsetMaps_->find(lastGnsid); nsIt != offsetMaps_->end()) {
                activeMap = &nsIt->second;
            } else if (valueSizes_ != nullptr) {
                if (const auto szIt = valueSizes_->find(lastGnsid); szIt != valueSizes_->end()) {
                    // Allow manually configured non-model namespaces (e.g., SGLang warmup
                    // default:4096) to pass through when accessed as a single whole object.
                    passthroughLimit = szIt->second;
                }
            }
        }

        const auto length = entry.buffer.region.size;
        if (activeMap == nullptr) {
            if (passthroughLimit > 0 && entry.offset == 0 && length > 0 &&
                length <= kMaxIoLength && length <= passthroughLimit) {
                continue;
            }
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "offset map not configured for gnsid=" +
                                     std::to_string(lastGnsid));
        }

        const auto offIt = activeMap->offsetMap.find(entry.offset);
        if (offIt == activeMap->offsetMap.end()) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "raw offset not found in offset map: offset=" +
                                     std::to_string(entry.offset) + " gnsid=" +
                                     std::to_string(lastGnsid));
        }
        if (length != offIt->second.expectedLength) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "slice length mismatch with offset map: length=" +
                                     std::to_string(length) + " expected=" +
                                     std::to_string(offIt->second.expectedLength));
        }
        if (!activeMap->isIdentity) { entry.offset = offIt->second.asuOffset; }
    }
    return Status::OK();
}

Status ClientTaskManager::AlignOffsets(ClientTask& task, CursorMap& cursors, CursorUpdates& updates,
                                       bool load)
{
    if (offsetAlignmentBytes_ <= 1 || task.entries.empty()) { return Status::OK(); }
    if (offsetMaps_ != nullptr && !offsetMaps_->empty()) {
        return AlignWithOffsetMap(task.entries);
    }
    if (engine_ == InferenceEngine::SGLANG) { return AlignFixedOffsets(task.entries); }
    if (engine_ != InferenceEngine::VLLM_ASCEND) { return Status::OK(); }
    const auto& entries = task.entries;
    for (std::size_t first = 0; first < entries.size();) {
        const CursorKey key{entries[first].key.gnsid, entries[first].key.keyBytes};
        auto last = first + 1;
        while (last < entries.size() && entries[last].key.gnsid == key.gnsid &&
               entries[last].key.keyBytes == key.keyBytes) {
            ++last;
        }
        const auto size = valueSizes_->find(key.gnsid);
        if (size == valueSizes_->end() || size->second == 0 ||
            size->second > kMaxIoOffset + kMaxIoLength) {
            return Status::Error(
                StatusCode::INVALID_ARGUMENT,
                "ordered offset alignment requires a valid namespace value size: gnsid=" +
                    std::to_string(key.gnsid));
        }
        auto [it, inserted] = updates.try_emplace(key);
        auto& update = it->second;
        if (inserted && entries[first].offset != 0) {
            const auto active = cursors.find(key);
            if (active != cursors.end()) { update.offset = active->second; }
        }
        for (auto index = first; index < last; ++index) {
            auto& entry = task.entries[index];
            if (entry.buffer.region.size == 0 || entry.buffer.region.size > kMaxIoLength) {
                return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid ordered slice length");
            }
            auto status = AlignOrderedSlice(entry, size->second, update, load);
            if (!status.ok()) { return status; }
        }
        first = last;
    }
    return Status::OK();
}

Status ClientTaskManager::Process(const ClientTaskPtr& task)
{
    if (!task) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "client task context is null");
    }
    task->state.store(ClientTaskState::INFLIGHT, std::memory_order_release);

    const bool load = task->opType == AsuOpType::LOAD || task->opType == AsuOpType::BATCH_LOAD;
    auto& cursors = load ? readCursors_ : writeCursors_;
    CursorUpdates updates;
    auto status = AlignOffsets(*task, cursors, updates, load);
    if (status.ok()) { status = BuildTransportTasks(task); }
    if (!status.ok()) {
        CompleteWithError(task, status);
        return status;
    }
    std::size_t dispatched = 0;
    const auto dispatchStatus = DispatchTask(task, dispatched);
    if (!updates.empty()) {
        // Keep the old cursor for keys whose transport task was never submitted.
        for (auto index = dispatched; index < task->transportTasks.size(); ++index) {
            for (const auto& entry : task->transportTasks[index]->entries) {
                const auto& key = entry.key;
                updates.erase(CursorKey{key.gnsid, key.keyBytes});
            }
        }
        for (const auto& [key, update] : updates) {
            if (update.complete) {
                cursors.erase(key);
            } else {
                cursors.insert_or_assign(key, update.offset);
            }
        }
    }
    if (dispatchStatus.ok()) {
        metrics::UpdateStats(KV_METRIC("kv_client_task_process_duration_seconds"),
                             std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                           task->processingStartedAt)
                                 .count());
    }
    return dispatchStatus;
}

void ClientTaskManager::CompleteWithError(const ClientTaskPtr& task, const Status& status)
{
    std::lock_guard<std::mutex> lock{task->waitMu};
    std::fill(task->entryStatus.begin(), task->entryStatus.end(), status);
    task->finalStatus = status;
    RecordClientTaskCompletion(*task);
    KV_ERROR("ASU client task failed: client_task_id={} op={} code={} message={}.", task->taskId,
             AsuOpTypeName(task->opType), static_cast<int>(status.code), status.message);
    task->state.store(ClientTaskState::COMPLETED, std::memory_order_release);
    task->cv.notify_all();
}

void ClientTaskManager::CompleteTransportTask(const ClientTaskPtr& task,
                                              std::size_t transportTaskIndex, TaskResult result)
{
    std::lock_guard<std::mutex> lock(task->waitMu);
    auto& transportTask = task->transportTasks[transportTaskIndex];
    if (transportTask->clientCompleted) { return; }

    auto completionStatus = result.status;
    bool invalidQueryResult = false;
    if (task->opType == AsuOpType::QUERY && completionStatus.ok()) {
        if (!result.queryResult.has_value()) {
            completionStatus =
                Status::Error(StatusCode::INTERNAL_ERROR, "transport query result is missing");
            invalidQueryResult = true;
        } else if (result.queryResult->exists.size() != transportTask->originalIndices.size()) {
            completionStatus =
                Status::Error(StatusCode::INTERNAL_ERROR, "transport query result size mismatch");
            invalidQueryResult = true;
        } else {
            for (std::size_t index = 0; index < transportTask->originalIndices.size(); ++index) {
                task->queryResult.exists[transportTask->originalIndices[index]] =
                    result.queryResult->exists[index];
            }
        }
    }

    transportTask->clientCompleted = true;
    transportTask->finalStatus = completionStatus;
    for (std::size_t index = 0; index < transportTask->originalIndices.size(); ++index) {
        task->entryStatus[transportTask->originalIndices[index]] =
            !invalidQueryResult && index < result.entryStatus.size() ? result.entryStatus[index]
                                                                     : completionStatus;
    }

    if (task->remainingTransportTasks.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        Finalize(task);
    }
}

void ClientTaskManager::CompleteUndispatchedTransportTasks(const ClientTaskPtr& task,
                                                           std::size_t firstTransportTaskIndex,
                                                           const Status& dispatchStatus)
{
    std::lock_guard<std::mutex> lock(task->waitMu);
    for (std::size_t index = firstTransportTaskIndex; index < task->transportTasks.size();
         ++index) {
        auto& failedTask = task->transportTasks[index];
        failedTask->clientCompleted = true;
        failedTask->finalStatus =
            index == firstTransportTaskIndex
                ? dispatchStatus
                : Status::Error(StatusCode::CANCELED,
                                "transport task not dispatched after a dispatch failure");
        for (auto originalIndex : failedTask->originalIndices) {
            task->entryStatus[originalIndex] = failedTask->finalStatus;
        }
        task->remainingTransportTasks.fetch_sub(1, std::memory_order_acq_rel);
    }

    if (task->AllTransportTasksCompleted()) { Finalize(task); }
}

void ClientTaskManager::Finalize(const ClientTaskPtr& task)
{
    if (task->opType == AsuOpType::QUERY) {
        task->queryResult.prefixHitKeys = 0;
        for (auto exists : task->queryResult.exists) {
            if (exists == 0) { break; }
            ++task->queryResult.prefixHitKeys;
        }
    }

    std::size_t failedTransportTasks = 0;
    for (const auto& transportTask : task->transportTasks) {
        if (transportTask->finalStatus.ok()) { continue; }

        ++failedTransportTasks;
        const auto itemCount = transportTask->entries.empty() ? transportTask->keys.size()
                                                              : transportTask->entries.size();
        KV_ERROR(
            "ASU client transport task failed: client_task_id={} op={} nodeId={} "
            "transport_task_id={} item_count={} code={} message={}.",
            task->taskId, AsuOpTypeName(task->opType), transportTask->nodeId, transportTask->taskId,
            itemCount, static_cast<int>(transportTask->finalStatus.code),
            transportTask->finalStatus.message);
    }
    task->finalStatus = failedTransportTasks == 0 ? Status::OK()
                                                  : Status::Error(StatusCode::PARTIAL_FAILED,
                                                                  "client task partially failed");
    RecordClientTaskCompletion(*task);
    if (task->finalStatus.ok()) {
        KV_DEBUG("ASU client task completed: client_task_id={} op={} transport_tasks={}.",
                 task->taskId, AsuOpTypeName(task->opType), task->transportTasks.size());
    }
    task->state.store(ClientTaskState::COMPLETED, std::memory_order_release);
    task->cv.notify_all();
}

Status ClientTaskManager::BuildTransportTasks(const ClientTaskPtr& task)
{
    auto snapshot = task->viewSnapshot;
    if (!snapshot || !snapshot->router || snapshot->transports.empty()) {
        return Status::Error(StatusCode::NOT_INITIALIZED, "client has no ASU transports");
    }

    const auto routes = task->opType == AsuOpType::QUERY || task->opType == AsuOpType::DELETE
                            ? snapshot->router->RouteKeys(ToRouterKeys(task->keys))
                            : snapshot->router->RouteKeys(ExtractEntryKeys(task->entries));
    for (const auto& [nodeId, indices] : routes) {
        if (snapshot->transports.find(nodeId) == snapshot->transports.end()) {
            return AddContext(
                Status::Error(StatusCode::NOT_FOUND, "routed asu transport not found"),
                "nodeId=" + std::to_string(nodeId));
        }
    }

    const bool keyOnly = task->opType == AsuOpType::QUERY || task->opType == AsuOpType::DELETE;
    for (const auto& [nodeId, indices] : routes) {
        std::unordered_map<std::uint32_t, std::size_t> transportTaskIndexByGnsid;
        for (auto index : indices) {
            const auto gnsid = keyOnly ? task->keys[index].gnsid : task->entries[index].key.gnsid;
            const auto [iter, inserted] =
                transportTaskIndexByGnsid.try_emplace(gnsid, task->transportTasks.size());
            if (inserted) {
                auto transportTask = std::make_shared<TransportTask>();
                transportTask->nodeId = nodeId;
                transportTask->transport = snapshot->transports.at(nodeId);
                transportTask->namespaceId = GetTargetNamespaceId(nodeId, gnsid);
                task->transportTasks.push_back(std::move(transportTask));
            }
            auto& transportTask = task->transportTasks[iter->second];
            transportTask->originalIndices.push_back(index);
            if (keyOnly) {
                transportTask->keys.push_back(std::move(task->keys[index]));
            } else {
                transportTask->entries.push_back(std::move(task->entries[index]));
            }
        }
    }
    std::vector<ResolvedKVBuffer>{}.swap(task->entries);
    std::vector<ResolvedCacheKey>{}.swap(task->keys);
    task->remainingTransportTasks.store(task->transportTasks.size(), std::memory_order_release);
    task->remainingTransportSendTasks.store(task->transportTasks.size(), std::memory_order_release);
    return Status::OK();
}

Status ClientTaskManager::DispatchTask(const ClientTaskPtr& task, std::size_t& dispatched)
{
    if (task->transportTasks.empty()) {
        std::lock_guard<std::mutex> lock(task->waitMu);
        Finalize(task);
        return Status::OK();
    }

    for (; dispatched < task->transportTasks.size(); ++dispatched) {
        const auto taskIndex = dispatched;
        auto& transportTask = task->transportTasks[taskIndex];
        auto transport = transportTask->transport.lock();

        std::weak_ptr<ClientTask> clientTask = task;
        transportTask->onComplete = [clientTask, taskIndex](TaskResult result) {
            auto task = clientTask.lock();
            if (!task) { return; }
            CompleteTransportTask(task, taskIndex, std::move(result));
        };
        transportTask->onSendComplete = [clientTask] {
            auto task = clientTask.lock();
            if (!task) { return; }
            if (task->remainingTransportSendTasks.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                metrics::UpdateStats(KV_METRIC("kv_client_task_send_duration_seconds"),
                                     std::chrono::duration<double>(
                                         std::chrono::steady_clock::now() - task->submittedAt)
                                         .count());
            }
        };
        transportTask->opType = task->opType;
        auto status = transport->Submit(transportTask);
        if (!status.ok()) {
            const auto dispatchStatus =
                AddContext(status, "nodeId=" + std::to_string(transportTask->nodeId));
            CompleteUndispatchedTransportTasks(task, taskIndex, dispatchStatus);
            return dispatchStatus;
        }
    }
    return Status::OK();
}

Status ClientTaskManager::BuildResult(const ClientTaskPtr& task, TaskResult& result)
{
    result.status = task->Done()
                        ? task->finalStatus
                        : Status::Error(StatusCode::IN_PROGRESS, "client task in progress");
    result.entryStatus = task->entryStatus;
    if (task->opType == AsuOpType::QUERY) {
        result.queryResult = task->queryResult;
    } else {
        result.queryResult.reset();
    }
    return result.status;
}

Status ClientTaskManager::WaitContext(const ClientTaskPtr& task, std::uint64_t waitTimeoutMs,
                                      TaskResult& result)
{
    if (!task) { return Status::Error(StatusCode::TASK_NOT_FOUND, "client task not found"); }

    std::unique_lock<std::mutex> lock(task->waitMu);
    const bool done = task->cv.wait_for(lock, std::chrono::milliseconds(waitTimeoutMs),
                                        [task] { return task->Done(); });
    BuildResult(task, result);
    if (!done) {
        result.status = Status::Error(
            StatusCode::TIMEOUT,
            "client task wait timeout: client_task_id=" + std::to_string(task->taskId) +
                " op=" + AsuOpTypeName(task->opType) + " wait_ms=" + std::to_string(waitTimeoutMs));
        KV_ERROR("ASU client task wait timeout: client_task_id={} op={} wait_ms={}.", task->taskId,
                 AsuOpTypeName(task->opType), waitTimeoutMs);
    }
    return result.status;
}

}  // namespace kv
