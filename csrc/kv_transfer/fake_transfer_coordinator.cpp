#include "kv_transfer/fake_transfer_coordinator.h"

#include <algorithm>
#include <utility>

namespace laoyao::infer {

FakeTransferCoordinator::FakeTransferCoordinator(KVManager& kv_manager, std::function<void()> wakeup)
    : kv_manager_(kv_manager), wakeup_(std::move(wakeup)) {}

bool FakeTransferCoordinator::drive() { return admit_pending(); }

HandoffMeta FakeTransferCoordinator::export_request(const std::string& request_id, std::span<const TokenId>) {
    HandoffMeta meta{
        .source_address = "fake",
        .export_id = "fake-" + std::to_string(next_export_seq_++),
    };
    // Fake Decode：无需真实 D 端拉取，立即登记释放，下一轮 retire_and_admit 立刻退出 PromptLast 归还 KV 页。
    released_exports_.push_back({request_id});
    notify_wakeup();
    return meta;
}

void FakeTransferCoordinator::cancel_export(const std::string& request_id) {
    std::erase_if(released_exports_, [&](const ExportRelease& rel) { return rel.request_id == request_id; });
}

void FakeTransferCoordinator::submit_pull(const std::string& request_id, const RemoteKVHint&,
                                          std::span<const TokenId> prompt_token_ids,
                                          std::span<const PoolId> allowed_pools, std::span<const PoolId> target_pools,
                                          std::span<const MultimodalSpan>) {
    if (prompt_token_ids.empty()) {
        ready_outcomes_.push_back({request_id, false, true, 0, {}});
        notify_wakeup();
        return;
    }
    pending_pulls_.push_back({
        request_id,
        std::vector<TokenId>(prompt_token_ids.begin(), prompt_token_ids.end()),
        std::vector<PoolId>(allowed_pools.begin(), allowed_pools.end()),
        std::vector<PoolId>(target_pools.begin(), target_pools.end()),
    });
    if (admit_pending()) notify_wakeup();
}

void FakeTransferCoordinator::cancel_pull(const std::string& request_id) {
    std::erase_if(pending_pulls_, [&](const PendingPull& p) { return p.request_id == request_id; });
    std::erase_if(ready_outcomes_, [&](const PullOutcome& o) { return o.request_id == request_id; });
}

std::vector<PullOutcome> FakeTransferCoordinator::take_pull_outcomes() { return std::exchange(ready_outcomes_, {}); }

std::vector<ExportRelease> FakeTransferCoordinator::take_released_exports() {
    return std::exchange(released_exports_, {});
}

bool FakeTransferCoordinator::try_settle_pull(const PendingPull& pull) {
    const auto groups = kv_manager_.groups();
    const auto page_size = kv_manager_.page_size();
    const auto prompt_len = pull.prompt_tokens.size();
    const auto num_pages = (prompt_len + page_size - 1) / page_size;
    const bool has_tail = (prompt_len % page_size) != 0;

    // 复用与 TransferManager 完全一致的 PendingKV(publish=false) 契约：
    // 跳过远端 RPC 与 RDMA 拷贝，按各组 required_pages 只预留存活槽（Full 全量、SWA 尾窗、KDA 1 槽），绝不发布假前缀。
    std::vector<PendingKV::Target> targets;
    for (std::size_t g = 0; g < groups.size(); ++g) {
        if (!groups[g].publishes_working_slot()) {
            targets.push_back({g, prompt_len, {}, /*publish=*/false});
            continue;
        }
        const auto req_pages = groups[g].required_pages(num_pages, page_size);
        const auto keep =
            req_pages >= num_pages ? num_pages : std::min(num_pages, req_pages + (has_tail ? std::size_t{1} : 0));
        const auto start_idx = num_pages - keep;
        for (std::size_t idx = start_idx; idx < num_pages; ++idx) {
            const auto end_tokens = std::min((idx + 1) * page_size, prompt_len);
            targets.push_back({g, end_tokens, {}, /*publish=*/false});
        }
    }

    const kv::Request kv_req{
        .request_id = pull.request_id,
        .token_ids = pull.prompt_tokens,
        .targets = targets,
        .allowed_pools = pull.allowed_pools,
        .allocate_targets = true,
        .target_pools = pull.target_pools,
    };
    auto batch = kv_manager_.exchange({&kv_req, 1});
    auto pending = batch.grants.front().pending;
    if (!targets.empty() && !pending) {
        // 池满 OOM：清理本次创建的空请求账本，留在 pending_pulls_ 做背压重试。
        (void)kv_manager_.exchange({}, {}, {&pull.request_id, 1});
        return false;
    }

    if (pending) {
        std::vector<KVManager::Completion> completions;
        completions.reserve(pending->size());
        for (std::size_t i = 0; i < pending->size(); ++i) {
            if (pending->produces(i)) completions.push_back(KVManager::Completion::succeed(pending, i));
        }
        if (!completions.empty()) (void)kv_manager_.exchange({}, completions);
    }
    // 清掉 RequestKV 侧旧 PendingKV 租约；随后局部 pending 离开作用域析构归还暂存引用（与 TransferManager 一致）。
    const kv::Request finish_req{.request_id = pull.request_id,
                                 .token_ids = pull.prompt_tokens,
                                 .allowed_pools = pull.allowed_pools};
    (void)kv_manager_.exchange({&finish_req, 1});
    return true;
}

bool FakeTransferCoordinator::admit_pending() {
    if (pending_pulls_.empty()) return false;
    // 同目标池集合按 FCFS 背压，避免小请求饿死大上下文请求，同时不阻塞其他空闲 DP 域。
    std::vector<std::vector<PoolId>> blocked_targets;
    bool admitted_any = false;
    auto it = pending_pulls_.begin();
    while (it != pending_pulls_.end()) {
        const bool is_blocked = std::ranges::any_of(
            blocked_targets, [&](const auto& pools) { return pools == it->target_pools; });
        if (is_blocked) {
            ++it;
            continue;
        }
        if (try_settle_pull(*it)) {
            ready_outcomes_.push_back({std::move(it->request_id), true, true, it->prompt_tokens.size(), {}});
            it = pending_pulls_.erase(it);
            admitted_any = true;
        } else {
            blocked_targets.push_back(it->target_pools);
            ++it;
        }
    }
    return admitted_any;
}

}  // namespace laoyao::infer
