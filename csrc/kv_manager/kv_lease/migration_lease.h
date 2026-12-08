#pragma once

#include "kv_manager/kv_lease/prefix_pin.h"
#include "kv_manager/prefix_manager/prefix_resource.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace laoyao::infer {

// 单个已发布槽位的本地多级/多域迁址租约（Demote：HBM -> 共享 DRAM 降级；Promote：共享 DRAM -> HBM 升迁）。
// 仅 TieredMigrator 可创建与结算；未结算时最后一份引用析构将通过 RAII 自动安全回滚（Demote 退目标页+解锁源 pin，Promote 仅解锁源 pin）。
class MigrationLease {
public:
    enum class Kind { Demote, Promote };
    enum class State { Pending, Committed, Aborted };

    MigrationLease(const MigrationLease&) = delete;
    MigrationLease& operator=(const MigrationLease&) = delete;
    MigrationLease(MigrationLease&&) = delete;
    MigrationLease& operator=(MigrationLease&&) = delete;
    // 未结算即销毁时，自动将状态转为 Aborted，安全回滚资源并释放源页 PrefixPin。
    ~MigrationLease();

    // 实例内唯一的迁址编号，可直接作为 StepPlan / ExecutionPlan / WorkerOutput 的 transfer_id。
    [[nodiscard]] std::uint64_t migration_id() const { return migration_id_; }
    [[nodiscard]] Kind kind() const { return kind_; }
    [[nodiscard]] State state() const { return state_; }
    [[nodiscard]] const PrefixKey& key() const { return key_; }
    [[nodiscard]] std::span<const PhysicalPage> src_pages() const { return src_pages_; }
    [[nodiscard]] std::span<const PhysicalPage> dst_pages() const { return dst_pages_; }

private:
    friend class TieredMigrator;

    // 归还预领物理页的弱引用桥接，保证租约比 KVManager 活得更久时析构绝不悬空。
    struct RollbackBridge {
        std::function<void(std::span<const PhysicalPage>)> release_pages;
    };

    MigrationLease(std::uint64_t migration_id, Kind kind, PrefixKey key, PrefixPin src_pin,
                   std::vector<PhysicalPage> src_pages, std::vector<PhysicalPage> dst_pages,
                   std::weak_ptr<RollbackBridge> rollback);

    // 放弃在途迁址并立即归还持有资源与源 pin（幂等）。
    void abort() const noexcept;

    std::uint64_t migration_id_ = 0;
    Kind kind_ = Kind::Demote;
    mutable State state_ = State::Pending;
    PrefixKey key_{};
    mutable PrefixPin src_pin_;
    std::vector<PhysicalPage> src_pages_;
    std::vector<PhysicalPage> dst_pages_;
    mutable std::weak_ptr<RollbackBridge> rollback_;
};

}  // namespace laoyao::infer
