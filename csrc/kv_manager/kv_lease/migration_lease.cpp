#include "kv_manager/kv_lease/migration_lease.h"

#include "kv_manager/prefix_manager/prefix_manager.h"

#include <utility>

namespace laoyao::infer {

MigrationLease::MigrationLease(std::uint64_t migration_id, Kind kind, PrefixKey key, PrefixPin src_pin,
                               std::vector<PhysicalPage> src_pages, std::vector<PhysicalPage> dst_pages,
                               std::weak_ptr<detail::PageRollbackBridge> rollback)
    : migration_id_(migration_id),
      kind_(kind),
      key_(std::move(key)),
      src_pin_(std::move(src_pin)),
      src_pages_(std::move(src_pages)),
      dst_pages_(std::move(dst_pages)),
      rollback_(std::move(rollback)) {}

MigrationLease::~MigrationLease() { abort(); }

void MigrationLease::abort() const noexcept {
    if (state_ != State::Pending) return;
    state_ = State::Aborted;
    auto bridge = rollback_.lock();
    rollback_.reset();
    // Promote 的目标 HBM 页归 RequestKV 所有，仅 Demote 租约析构/回滚时归还预领目标页。
    if (kind_ == Kind::Demote && bridge && bridge->release_pages && !dst_pages_.empty()) {
        bridge->release_pages(dst_pages_);
    }
    PrefixManager::unpin(src_pin_);
}

}  // namespace laoyao::infer
