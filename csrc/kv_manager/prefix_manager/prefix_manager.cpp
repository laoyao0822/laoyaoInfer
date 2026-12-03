#include "kv_manager/prefix_manager/prefix_manager.h"

#include "kv_manager/prefix_manager/detail/prefix_index.h"
#include "kv_manager/prefix_manager/detail/prefix_length.h"
#include "kv_manager/types/kv_exchange.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace laoyao::infer {
namespace detail {

// 按组内的淘汰策略比较两个候选槽位。
bool SlotOrder::operator()(const PrefixSlot* a, const PrefixSlot* b) const noexcept {
    return before(a->candidate, b->candidate);
}

// 取摘要开头的字节作为本地散列值，查表时仍以完整的 BlockHash 判断相等。
std::size_t HashBucket::operator()(const BlockHash& hash) const noexcept {
    std::size_t bucket;
    std::memcpy(&bucket, hash.data(), sizeof(bucket));
    return bucket;
}

// 校验页大小和组布局，为每个缓存组建立独立的淘汰集合。
PrefixIndex::PrefixIndex(std::size_t page_size, std::vector<CacheGroup> groups, EvictionPolicy policy)
    : page_size(page_size), groups(std::move(groups)) {
    if (page_size == 0 || this->groups.empty()) throw std::invalid_argument("empty prefix cache layout");
    evictable.assign(this->groups.size(), EvictableSlots{SlotOrder{policy}});
}

// 首次登记槽位并加入淘汰集合，重复登记直接返回原槽位。
std::pair<PrefixSlot*, bool> PrefixIndex::insert_slot(const BlockHash& hash, PrefixResource resource) {
    auto [it, created] = entries.try_emplace(hash, groups.size());
    auto& slot = it->second.slots[resource.group_id];
    if (slot.key) return {&slot, false};

    auto& order = evictable[resource.group_id];
    slot.candidate = {std::move(resource), clock + 1};
    try {
        slot.position = order.insert(order.end(), &slot);
    } catch (...) {
        slot.candidate = {};
        if (created) entries.erase(it);
        throw;
    }
    ++clock;
    slot.key = &it->first;
    ++revision;
    return {&slot, true};
}

// 沿哈希链找到所有组都能恢复的最远页末，返回截至该位置的条目序列。
std::vector<PrefixEntry*> PrefixIndex::match_path(std::span<const BlockHash> hashes) {
    std::vector<PrefixEntry*> path;
    PrefixLength length(groups, page_size);
    for (const auto& hash : hashes) {
        auto it = entries.find(hash);
        auto* entry = it == entries.end() ? nullptr : &it->second;
        if (!length.append([entry](std::size_t g) { return entry && entry->slots[g].key; })) break;
        path.push_back(entry);
    }
    path.resize(length.matched_pages());
    return path;
}

// 增加一次 pin 并更新访问顺序，首次 pin 时从淘汰集合摘下节点。
void PrefixIndex::acquire(PrefixSlot& slot) noexcept {
    auto& order = evictable[slot.candidate.resource.group_id];
    if (slot.pins++ == 0) slot.pinned_node = order.extract(slot.position);
    slot.candidate.last_used = ++clock;
}

// 归还一次 pin，最后一个持有者离开时把原节点放回淘汰集合。
void PrefixIndex::release(PrefixSlot& slot) noexcept {
    if (--slot.pins != 0) return;
    auto& order = evictable[slot.candidate.resource.group_id];
    slot.position = order.insert(order.end(), std::move(slot.pinned_node));
}

}  // namespace detail

// 按实例的页大小、缓存组和淘汰策略创建本地前缀索引。
PrefixManager::PrefixManager(std::size_t page_size, std::vector<CacheGroup> groups, EvictionPolicy policy)
    : index_(std::make_shared<detail::PrefixIndex>(page_size, std::move(groups), policy)) {}

// 一页只读一次。两条长度使用同一组恢复规则，预测长度还可以使用仍有生产者的槽位。
bool PrefixManager::try_search(const BlockHashChain& chain, const PendingLookup& pending,
                               std::optional<std::uint64_t>& revision, kv::SearchResult& result) const {
    detail::PrefixLength published(index_->groups, index_->page_size);
    std::optional<detail::PrefixLength> projected;
    if (pending) projected.emplace(index_->groups, index_->page_size);
    std::vector<std::uint8_t> ready(index_->groups.size());
    auto present = [&](std::size_t g) { return ready[g] != 0; };
    for (const auto& hash : chain.pages()) {
        if (!try_read_page(hash, ready, revision)) return false;
        bool can_extend = published.append(present);
        if (projected) {
            bool readable = true;
            can_extend = projected->append([&](std::size_t g) {
                if (present(g)) return true;
                if (!readable) return false;
                const auto viable = pending({hash, g});
                readable = viable.has_value();
                return viable.value_or(false);
            });
            if (!readable) return false;
        }
        if (!can_extend) break;
    }
    result = {.ready_tokens = published.matched_pages() * index_->page_size};
    if (projected) result.potential_tokens = static_cast<std::int64_t>(projected->matched_pages() * index_->page_size);
    return true;
}

// 只复制一个哈希下各缓存组的就绪标记，随即归还索引锁。
bool PrefixManager::try_read_page(const BlockHash& hash, std::span<std::uint8_t> ready,
                                  std::optional<std::uint64_t>& revision) const {
    std::unique_lock lock(index_->mutex, std::try_to_lock);
    if (!lock || (revision && *revision != index_->revision)) return false;
    revision = index_->revision;
    const auto it = index_->entries.find(hash);
    for (std::size_t g = 0; g < ready.size(); ++g) {
        ready[g] = it != index_->entries.end() && it->second.slots[g].key;
    }
    return true;
}

// 按固定的组布局检查发布边界。
bool PrefixManager::can_publish(std::size_t end, std::size_t group_id) const {
    const auto& index = *index_;
    return group_id < index.groups.size() && index.valid_end(end, index.groups[group_id]);
}

// 单整数入口保留调用方给出的设备标识。
bool PrefixManager::publish(const BlockHashChain& chain, std::size_t end, std::size_t group_id, std::uint64_t handle) {
    return publish(chain, {group_id, end, handle});
}

// 将整份资源登记在指定页末的组槽中。
bool PrefixManager::publish(const BlockHashChain& chain, PrefixResource resource) {
    auto& index = *index_;
    if (!index.valid_end(resource.end, index.groups.at(resource.group_id))) return false;
    const auto page_count = resource.end / index.page_size;
    if (page_count > chain.pages().size()) return false;

    std::lock_guard lock(index.mutex);
    return index.insert_slot(chain.pages()[page_count - 1], std::move(resource)).second;
}

// 在同一把索引锁内匹配最长可恢复前缀，并取得各组恢复所需的槽位引用。
PrefixMatch PrefixManager::match_and_pin(const BlockHashChain& chain) {
    auto& index = *index_;
    std::lock_guard lock(index.mutex);
    const auto path = index.match_path(chain.pages());
    if (path.empty()) return {};

    PrefixPin pin;
    for (std::size_t g = 0; g < index.groups.size(); ++g) {
        const auto needed = index.groups[g].required_pages(path.size(), index.page_size);
        for (auto i = path.size() - needed; i < path.size(); ++i) pin.slots_.push_back(&path[i]->slots[g]);
    }
    pin.acquire(index_);
    return {path.size() * index.page_size, std::move(pin)};
}

// 只查指定哈希的组槽，并在索引锁内取得引用。
PrefixPin PrefixManager::pin_ready(const PrefixKey& key) {
    auto& index = *index_;
    if (key.group_id >= index.groups.size()) return {};
    std::lock_guard lock(index.mutex);
    auto it = index.entries.find(key.hash);
    if (it == index.entries.end()) return {};
    auto& slot = it->second.slots[key.group_id];
    if (!slot.key) return {};
    PrefixPin pin;
    pin.slots_.push_back(&slot);
    pin.acquire(index_);
    return pin;
}

// 先备齐每份 pin 的空间，持锁登记后只执行无异常的引用交接。
bool PrefixManager::publish_to_pins(const BlockHash& hash, PrefixResource resource, std::span<PrefixPin> pins) {
    for (auto& pin : pins) pin.slots_.resize(1);
    auto& index = *index_;
    std::lock_guard lock(index.mutex);
    auto [slot, accepted] = index.insert_slot(hash, std::move(resource));
    for (auto& pin : pins) {
        pin.slots_.front() = slot;
        pin.acquire(index_);
    }
    return accepted;
}

// 发布并为一个接收者取得原槽位或新槽位的引用。
PrefixPublishResult PrefixManager::publish_and_pin(const PrefixKey& key, PrefixResource resource) {
    if (!valid_publication(key, resource)) return {};
    PrefixPublishResult result;
    result.accepted = publish_to_pins(key.hash, std::move(resource), {&result.pin, 1});
    return result;
}

// 在登记前备齐接收者的凭据，同键的每份 pin 都保护索引中的同一份资源。
PrefixPublishBatchResult PrefixManager::publish_and_pin(const PrefixKey& key, PrefixResource resource,
                                                       std::size_t pin_count) {
    if (pin_count == 0 || !valid_publication(key, resource)) return {};
    PrefixPublishBatchResult result;
    result.pins.resize(pin_count);
    result.accepted = publish_to_pins(key.hash, std::move(resource), result.pins);
    return result;
}

// 每次移除一个完整的组槽，将其物理页列表一并交回调用方。
std::vector<PrefixResource> PrefixManager::evict(std::size_t group_id, std::size_t count) {
    auto& index = *index_;
    std::lock_guard lock(index.mutex);
    auto& order = index.evictable.at(group_id);
    const auto n = std::min(count, order.size());
    std::vector<PrefixResource> removed;
    removed.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        auto* slot = *order.begin();
        auto entry = index.entries.find(*slot->key);
        order.erase(order.begin());
        removed.push_back(std::move(slot->candidate.resource));
        slot->key = nullptr;
        ++index.revision;
        // 多个组共用一个哈希条目，最后一个槽清空后才删除条目。
        if (std::ranges::none_of(entry->second.slots, [](const auto& s) { return s.key; })) {
            index.entries.erase(entry);
        }
    }
    return removed;
}

}  // namespace laoyao::infer
