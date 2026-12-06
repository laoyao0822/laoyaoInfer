#include "kv_manager/kv_lease/prefix_pin.h"

#include "kv_manager/prefix_manager/detail/prefix_index.h"

#include <mutex>
#include <utility>

namespace laoyao::infer {

// 槽位列表已分配，在索引锁内逐一增加引用。
void PrefixPin::acquire(const std::shared_ptr<detail::PrefixIndex>& index, bool record_access) {
    index_ = index;
    for (auto* slot : slots_) index_->acquire(*slot, record_access);
}

// 凭据离开作用域时归还它持有的引用。
PrefixPin::~PrefixPin() { release(); }

// 先释放原有的 pin，再接管源凭据的索引和槽位。
PrefixPin& PrefixPin::operator=(PrefixPin&& other) noexcept {
    if (this != &other) {
        release();
        index_ = std::move(other.index_);
        slots_ = std::move(other.slots_);
    }
    return *this;
}

// 持有索引直到所有槽位的 pin 均已在锁内归还。
void PrefixPin::release() noexcept {
    auto index = std::move(index_);
    if (!index) return;
    auto slots = std::move(slots_);
    std::lock_guard lock(index->mutex);
    for (auto* slot : slots) index->release(*slot);
}

// 借用第 i 个组槽的资源记录，包括该槽所有分片的物理页。
const PrefixResource& PrefixPin::operator[](std::size_t i) const { return slots_[i]->resource; }

}  // namespace laoyao::infer
