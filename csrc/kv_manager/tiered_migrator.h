#pragma once

#include "kv_manager/kv_allocator/kv_allocator.h"
#include "kv_manager/kv_lease/migration_lease.h"
#include "kv_manager/pool_reserver.h"
#include "kv_manager/prefix_manager/prefix_manager.h"
#include "kv_manager/request_kv.h"
#include "kv_manager/types/kv_exchange.h"
#include "monitor/observer/kv_observer.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace laoyao::infer {

// KVManager 内部协作者：专管 L1(HBM) <-> L2(HostDRAM) 双向本地迁址与 MigrationLease 生命周期。
// 仅在 KVLayout 包含 HostDRAM 池时按需实例化，未开启 L2 时 KVManager 侧为 nullopt 零开销。
class TieredMigrator {
public:
    struct PromoteSlot {
        std::size_t group_id = 0;
        std::size_t page_idx = 0;
        bool is_restore_from = false;
    };

    TieredMigrator(KVAllocator& allocator, PrefixManager& prefixes, PoolReserver& reserver,
                   std::shared_ptr<detail::PageRollbackBridge> rollback, KVObserver* observer = nullptr);
    TieredMigrator(const TieredMigrator&) = delete;
    TieredMigrator& operator=(const TieredMigrator&) = delete;

    // 扫描请求账本中的 L2 HostDRAM 前缀槽，同时累加各组待升迁槽数。
    [[nodiscard]] std::vector<PromoteSlot> collect_promotions(const RequestKV& req,
                                                              std::span<std::size_t> promote_counts) const;
    // 在原子预留成功后完成 L2 -> L1 原地换槽、拆 pin 保活并签发 Promote 租约。
    void commit_promotions(RequestKV& req, std::span<const PromoteSlot> slots, ReservationId reservation,
                           std::span<const std::vector<PoolId>> per_group_pools,
                           std::vector<std::shared_ptr<const MigrationLease>>& out);
    // 执行 EvictionPolicy::plan_watermark() 产出的水位决策：先 Drop 腾挪，再为冷 HBM 槽颁发 Demote 租约。
    void apply_watermark(std::vector<std::shared_ptr<const MigrationLease>>& out);
    // 结算在途 Demote / Promote 租约。
    [[nodiscard]] bool settle(const kv::MigrationCompletion& completion);

private:
    [[nodiscard]] bool has_host_dram(std::span<const PhysicalPage> pages) const;

    KVAllocator& allocator_;
    PrefixManager& prefixes_;
    PoolReserver& reserver_;
    KVObserver* observer_ = nullptr;
    std::uint64_t next_migration_id_ = 1;
    std::shared_ptr<detail::PageRollbackBridge> rollback_;
};

}  // namespace laoyao::infer
