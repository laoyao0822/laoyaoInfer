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
    // Demote 与 Promote 租约均独立持有 dst_pages_ 引用，回滚/析构时统一归还并解锁源 pin。
    if (bridge && bridge->release_pages && !dst_pages_.empty()) {
        bridge->release_pages(dst_pages_);
    }
    PrefixManager::unpin(src_pin_);
}

}  // namespace laoyao::infer
