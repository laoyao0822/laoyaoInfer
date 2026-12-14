#pragma once

#include "kv_manager/kv_lease/migration_lease.h"
#include "kv_manager/kv_lease/pending_kv.h"
#include "kv_manager/kv_lease/prefix_pin.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace laoyao::infer::kv {

// search() 只读取 token_ids。exchange() 按请求 ID 登记前缀和目标，或按 page_hashes 做无状态只读前缀 pin。
struct Request {
    std::string request_id;
    std::span<const std::int32_t> token_ids{};
    std::span<const PendingKV::Target> targets{};  // 留空时只匹配可恢复前缀。
    // 可选：限制前缀复用仅接受全部物理页均落在该存储池集合内的槽位；留空表示不限制。
    std::span<const PoolId> allowed_pools{};
    // 可选：跨实例源端按外部链式 BlockHash[] 做无状态只读 PrefixPin（要求 request_id/token_ids/targets 均为空）。
    std::span<const BlockHash> page_hashes{};
    // 可选：配合 page_hashes 使用，仅当源端命中严格大于该 token 数时加 PrefixPin（用于 P->P 跳过不如本地长的远端前缀）。
    std::size_t min_match_tokens = 0;
    // 可选：为所有 produces == true 的目标段一次性原子预留目标物理页并挂在 PendingKV::dst_pages() 上托管（OOM 时 grant.pending 为空）。
    bool allocate_targets = false;
    std::span<const PoolId> target_pools{};
    // 可选：与 token_ids 对应的有序不重叠多模态区间，用于 BlockHashChain 混入 mm-hash。
    std::span<const MultimodalSpan> mm_spans{};
};

// 一条查询可恢复的前缀长度，单位为 token。
struct SearchResult {
    std::size_t ready_tokens = 0;        // 只计已发布的 KV。
    std::int64_t potential_tokens = -1;  // 包含仍可完成的在途生产，-1 表示本次未查询。
};

// 一条 Request 的匹配结果，Scheduler 可以跨 step 持有返回的租约。
struct Grant {
    std::size_t matched_tokens = 0;
    std::shared_ptr<const PrefixPin> pin;      // 命中长度为零时为空。
    std::shared_ptr<const PendingKV> pending;  // 有显式目标时，按申请顺序给出每一段。
};

// 生产方用原租约和目标下标交回一段 KV 的结果，pages 为空且 use_allocated_pages 为 false 表示生产失败或撤销。
struct Completion {
    std::shared_ptr<const PendingKV> lease;
    std::size_t segment = 0;            // 目标在这份租约中的下标，从 0 开始。
    std::vector<PhysicalPage> pages{};  // 手动传入已写完的物理页列表，空表示生产失败或撤销。
    bool use_allocated_pages = false;   // true 时直接采用 lease->dst_pages(segment) 完成结算。

    [[nodiscard]] static Completion succeed(std::shared_ptr<const PendingKV> lease, std::size_t segment) {
        return {std::move(lease), segment, {}, true};
    }
    [[nodiscard]] static Completion fail(std::shared_ptr<const PendingKV> lease, std::size_t segment) {
        return {std::move(lease), segment, {}, false};
    }
};

// 本地 L1 <-> L2 原地迁址的完成回执；success 为 false 表示搬运失败或取消（亦可直接丢弃租约触发 RAII 回滚）。
struct MigrationCompletion {
    std::shared_ptr<const MigrationLease> lease;
    bool success = true;
};

// 批量 prepare() 的单条步内请求描述：
// - 已入表请求（Prompt / Decode / Ready）仅需填 request_id、begin、end；
// - 未入表的 WAITING 请求额外携带 prompt_tokens（非空）与可选 allowed_pools，由 prepare 原子完成前缀匹配与必选槽预留。
struct StepRequest {
    std::string request_id;
    std::size_t begin = 0;
    std::size_t end = 0;
    std::span<const std::int32_t> prompt_tokens{};
    std::span<const PoolId> allowed_pools{};
    bool is_prefill = false;  // prompt_tokens 非空时生效：非可重算组保留末 token 供 Prefill 采样。
    std::span<const MultimodalSpan> mm_spans{};
};

// 批量 prepare() 返回的放行前缀条数及每条放行请求的实际命中前缀长度。
struct PrepareResult {
    std::size_t admitted = 0;
    std::vector<std::size_t> matched_tokens;
};

// exchange() 返回的整批申请结果、完成回执与按水位新颁发的迁址租约。
struct BatchResult {
    std::vector<Grant> grants;                                      // 与请求顺序一致。
    std::vector<bool> accepted;                                     // 与 PendingKV 回报顺序一致，未接收的物理页仍归提交方。
    std::vector<bool> migration_accepted;                           // 与 MigrationCompletion 回报顺序一致。
    std::vector<std::shared_ptr<const MigrationLease>> migrations;  // 本轮按水位新颁发的原地迁址租约。
};

}  // namespace laoyao::infer::kv
