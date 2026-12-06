#pragma once

#include "kv_manager/kv_lease/prefix_pin.h"
#include "kv_manager/prefix_manager/prefix_resource.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace laoyao::infer {

// 单个已发布槽位的本地多级/多域原地迁址租约（如 HBM -> 共享 DRAM 水位降级）。
// 仅 KVManager 可创建与结算；未结算时最后一份引用析构将通过 RAII 自动退回预领目标页并解锁源页。
class MigrationLease {
public:
    enum class State { Pending, Committed, Aborted };

    MigrationLease(const MigrationLease&) = delete;
    MigrationLease& operator=(const MigrationLease&) = delete;
    MigrationLease(MigrationLease&&) = delete;
    MigrationLease& operator=(MigrationLease&&) = delete;
    // 未结算即销毁时，自动将状态转为 Aborted，安全归还预领目标页并释放源页 PrefixPin。
    ~MigrationLease();

    // 实例内唯一的迁址编号，可直接作为 StepPlan / ExecutionPlan / WorkerOutput 的 transfer_id。
    [[nodiscard]] std::uint64_t migration_id() const { return migration_id_; }
    [[nodiscard]] State state() const { return state_; }
    [[nodiscard]] const PrefixKey& key() const { return key_; }
    [[nodiscard]] std::span<const PhysicalPage> src_pages() const { return src_pages_; }
    [[nodiscard]] std::span<const PhysicalPage> dst_pages() const { return dst_pages_; }

private:
    friend class KVManager;

    // 归还预领物理页的弱引用桥接，保证租约比 KVManager 活得更久时析构绝不悬空。
    struct RollbackBridge {
        std::function<void(std::span<const PhysicalPage>)> release_pages;
    };

    MigrationLease(std::uint64_t migration_id, PrefixKey key, PrefixPin src_pin, std::vector<PhysicalPage> src_pages,
                   std::vector<PhysicalPage> dst_pages, std::weak_ptr<RollbackBridge> rollback);

    // 放弃在途迁址并立即归还预领目标页与源 pin（幂等）。
    void abort() const noexcept;

    std::uint64_t migration_id_ = 0;
    mutable State state_ = State::Pending;
    PrefixKey key_{};
    mutable PrefixPin src_pin_;
    std::vector<PhysicalPage> src_pages_;
    std::vector<PhysicalPage> dst_pages_;
    mutable std::weak_ptr<RollbackBridge> rollback_;
};

}  // namespace laoyao::infer
