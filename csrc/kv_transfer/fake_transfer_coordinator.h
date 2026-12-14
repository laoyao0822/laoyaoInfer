#pragma once

#include "kv_manager/kv_manager.h"
#include "scheduler/kv_transfer_coordinator.h"

#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <vector>

namespace laoyao::infer {

// 单边实卡压测/开发用纯传输层假协调器（--kv-transfer-backend fake）：
// 零 gRPC、零 NIXL、零 Worker 传输通道，且零侵入 KVManager；
// P 侧导出后立刻释放 PromptLast，D 侧复用标准 KVManager::exchange() + PendingKV(publish=false) 跳过网络搬运原地结算。
class FakeTransferCoordinator final : public KVTransferCoordinator {
public:
    explicit FakeTransferCoordinator(KVManager& kv_manager, std::function<void()> wakeup = {});

    [[nodiscard]] bool accepts_synthetic_pull() const override { return true; }
    bool drive() override;
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> next_deadline() const override {
        return std::nullopt;
    }

    [[nodiscard]] HandoffMeta export_request(const std::string& request_id,
                                             std::span<const TokenId> handoff_tokens) override;
    void cancel_export(const std::string& request_id) override;
    void submit_pull(const std::string& request_id, const RemoteKVHint& hint,
                     std::span<const TokenId> prompt_token_ids, std::span<const PoolId> allowed_pools,
                     std::span<const PoolId> target_pools,
                     std::span<const MultimodalSpan> mm_spans = {}) override;
    void cancel_pull(const std::string& request_id) override;

    [[nodiscard]] std::vector<PullOutcome> take_pull_outcomes() override;
    [[nodiscard]] std::vector<ExportRelease> take_released_exports() override;
    [[nodiscard]] std::size_t pending_pull_count() const noexcept { return pending_pulls_.size(); }

private:
    struct PendingPull {
        std::string request_id;
        std::vector<TokenId> prompt_tokens;
        std::vector<PoolId> allowed_pools;
        std::vector<PoolId> target_pools;
    };

    bool try_settle_pull(const PendingPull& pull);
    bool admit_pending();
    void notify_wakeup() const {
        if (wakeup_) wakeup_();
    }

    KVManager& kv_manager_;
    std::function<void()> wakeup_;
    std::uint64_t next_export_seq_ = 1;
    std::deque<PendingPull> pending_pulls_;
    std::vector<PullOutcome> ready_outcomes_;
    std::vector<ExportRelease> released_exports_;
};

}  // namespace laoyao::infer
