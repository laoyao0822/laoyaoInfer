#pragma once

#include "engine/types/kv_delta.h"
#include "scheduler/plan/step_plan.h"
#include "scheduler/request/request_io/gateway_request.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace laoyao::infer {

enum class ExecutionKind { Prefill, Decode, Cleanup, Dummy };

// CudaGraphPlanner 预计算的单步执行形态；仅用于纯 Decode Full CUDA Graph，未启用时 ExecutionPlan::graph_meta 为空。
enum class GraphMode : std::uint8_t {
    Eager = 0,
    Full = 1,
};

struct GraphStepMeta {
    GraphMode mode = GraphMode::Eager;
    std::size_t padded_tokens = 0;  // 捕获 bucket token 数（Eager 时为 0）。
    std::size_t padded_bs = 0;      // Decode Full 对齐请求数（含 0 号槽 padding，Eager 时为 0）。

    bool operator==(const GraphStepMeta&) const = default;
};

// EpMetaPlanner 预计算的单步 EP/KDA-TP 锁步对齐元信息；未挂载 EpMetaPlanner 时 ExecutionPlan::ep_meta 为空。
struct EpStepMeta {
    std::size_t padded_tokens = 0;  // 组内对齐的单卡 token 数（含 Dummy / TP 切分 padding）。
    bool is_decode = true;          // 全锁步组一致的步态标志：true 表示组内非 Dummy rank 均为 Decode。

    bool operator==(const EpStepMeta&) const = default;
};

// CpPlanner 预计算的单步上下文并行可选元信息；未挂载 CpPlanner 或非 Prefill 步时 ExecutionPlan::cp_meta 为空。
struct CpStepMeta {
    std::size_t active_cp_size = 1;       // 本步参与切分的有效 CP 并行度。
    std::size_t padded_local_tokens = 0;  // 跨 CP 组对齐后的单卡本地 token 数（含尾部 padding）。

    bool operator==(const CpStepMeta&) const = default;
};

// 某个 rank 首次见到该请求时下发的全量初态（非首 PP stage 的 prompt_token_ids 为空）。
struct NewRequestExec {
    std::string request_id;
    std::vector<TokenId> prompt_token_ids = {};
    std::size_t max_new_tokens = 0;
    std::vector<TokenId> eos_token_ids = {};
    std::size_t begin = 0;
    std::size_t end = 0;
    bool sample = false;
    std::vector<GroupSlotDelta> slots = {};
    std::optional<TokenId> initial_decode_token = std::nullopt;
    SamplingParams sampling = {};
    // 仅 Prefill 首步且未被前缀命中覆盖的多模态输入项（非首 PP stage / Decode 步为空）。
    std::vector<MultimodalItem> multimodal_items = {};

    bool operator==(const NewRequestExec&) const = default;
};

// 某个 rank 已缓存该请求时的续步增量（仅携带本步新增的页号或窗口/初态变更）。
struct CachedRequestExec {
    std::string request_id;
    std::size_t begin = 0;
    std::size_t end = 0;
    bool sample = false;
    std::vector<GroupSlotDelta> slot_deltas = {};

    bool operator==(const CachedRequestExec&) const = default;
};

// 下发给单个 rank Worker 的本地池间单页搬运指令（例如 L1 HBM <-> L2 共享 DRAM）。
struct KVTransferOp {
    std::uint64_t transfer_id = 0;
    PoolId src_local_pool_id = 0;
    PageId src_page_id = 0;
    PoolId dst_local_pool_id = 0;
    PageId dst_page_id = 0;

    bool operator==(const KVTransferOp&) const = default;
};

// Engine 翻译并下发给单个 rank Worker 的单步物理执行计划。
struct ExecutionPlan {
    std::uint64_t step_id = 0;
    std::size_t rank = 0;
    ExecutionKind kind = ExecutionKind::Prefill;
    std::vector<NewRequestExec> new_requests = {};
    std::vector<CachedRequestExec> cached_requests = {};
    std::vector<std::string> finished_request_ids = {};  // 排序后的退场清理列表，保证各 TP rank 槽位回收一致。
    std::vector<KVTransferOp> transfers = {};            // 可选本地池间搬运指令，无搬运时为空。
    std::optional<GraphStepMeta> graph_meta = std::nullopt;  // 可选执行形态元信息，未挂载 CudaGraphPlanner 时为空。
    std::optional<EpStepMeta> ep_meta = std::nullopt;        // 可选 EP 对齐元信息，未挂载 EpMetaPlanner 时为空。
    std::optional<CpStepMeta> cp_meta = std::nullopt;        // 可选 CP 切分元信息，未挂载 CpPlanner 时为空。

    bool operator==(const ExecutionPlan&) const = default;
};

// 单个 Worker 回报的单条请求执行结果（支持 MTP 单步返回多 token 与部分确认终点）。
struct WorkerItemOutput {
    std::string request_id;
    std::size_t confirmed_end = 0;
    std::vector<TokenId> output_tokens = {};
    bool failed = false;

    bool operator==(const WorkerItemOutput&) const = default;
};

// Worker 回报给 Engine 的回包：step_id 有值时为 output_rank 计算步回包；为空时为任意 rank 的纯搬运完成回执。
struct WorkerOutput {
    std::optional<std::uint64_t> step_id = std::nullopt;
    std::size_t rank = 0;
    std::vector<WorkerItemOutput> items = {};
    std::vector<TransferResult> completed_transfers = {};

    bool operator==(const WorkerOutput&) const = default;
};

}  // namespace laoyao::infer
