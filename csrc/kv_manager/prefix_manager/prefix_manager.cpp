#include "kv_manager/prefix_manager/prefix_manager.h"

#include "kv_manager/prefix_manager/detail/prefix_index.h"
#include "kv_manager/prefix_manager/detail/prefix_length.h"
#include "kv_manager/types/kv_exchange.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace laoyao::infer {
namespace detail {

// 校验页大小和组布局，为每个缓存组创建独立的淘汰策略实例。
PrefixIndex::PrefixIndex(std::size_t page_size, std::vector<CacheGroup> groups, EvictionPolicyFactory policy_factory)
    : page_size(page_size), groups(std::move(groups)) {
    if (page_size == 0 || this->groups.empty() || !policy_factory) {
        throw std::invalid_argument("invalid prefix cache configuration");
    }
    policies.reserve(this->groups.size());
    for (std::size_t i = 0; i < this->groups.size(); ++i) {
        auto policy = policy_factory();
        if (!policy) throw std::invalid_argument("null eviction policy");
        policies.push_back(std::move(policy));
    }
}

// 首次登记槽位并通知淘汰策略，重复登记直接返回原槽位。
std::pair<PrefixSlot*, bool> PrefixIndex::insert_slot(const BlockHash& hash, PrefixResource resource,
                                                      const BlockHash* parent) {
    auto [it, _] = entries.try_emplace(hash, groups.size());
    const auto group_id = resource.group_id;
    auto& slot = it->second.slots[group_id];
    if (slot.key) return {&slot, false};

    PrefixSlot* parent_slot = nullptr;
    if (parent && groups[group_id].protects_parent()) {
        if (auto pit = entries.find(*parent); pit != entries.end() && pit->second.slots[group_id].key) {
            parent_slot = &pit->second.slots[group_id];
        }
    }

    slot.resource = std::move(resource);
    slot.key = &it->first;
    policies[group_id]->on_insert(*slot.key, slot.resource);
    sync_evictable(slot);
    if (parent_slot) {
        ++parent_slot->children;
        slot.parent = parent_slot;
        sync_evictable(*parent_slot);
    }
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

// 槽位淘汰资格发生翻转时，通知所属缓存组的淘汰策略。
void PrefixIndex::sync_evictable(PrefixSlot& slot) {
    const auto g = slot.resource.group_id;
    const bool now_evictable = groups[g].can_evict(slot.pins, slot.children);
    if (slot.evictable == now_evictable) return;
    slot.evictable = now_evictable;
    if (now_evictable) {
        policies[g]->on_evictable(*slot.key);
    } else {
        policies[g]->on_protected(*slot.key);
    }
}

// 增加一次 pin，同步保护状态并通知策略发生访问。
void PrefixIndex::acquire(PrefixSlot& slot) {
    ++slot.pins;
    sync_evictable(slot);
    policies[slot.resource.group_id]->on_access(*slot.key);
}

// 归还一次 pin，满足组件淘汰条件时恢复淘汰资格。
void PrefixIndex::release(PrefixSlot& slot) {
    --slot.pins;
    sync_evictable(slot);
}

}  // namespace detail

// 按实例的页大小、缓存组和淘汰策略创建本地前缀索引。
PrefixManager::PrefixManager(std::size_t page_size, std::vector<CacheGroup> groups,
                             EvictionPolicyFactory policy_factory)
    : index_(std::make_shared<detail::PrefixIndex>(page_size, std::move(groups), std::move(policy_factory))) {}

// 一页只读一次。两条长度使用同一组恢复规则，预测长度还可以使用仍有生产者的槽位。
kv::SearchResult PrefixManager::search(const BlockHashChain& chain, const PendingLookup& pending) const {
    detail::PrefixLength published(index_->groups, index_->page_size);
    std::optional<detail::PrefixLength> projected;
    if (pending) projected.emplace(index_->groups, index_->page_size);
    std::vector<std::uint8_t> ready(index_->groups.size());
    auto present = [&](std::size_t g) { return ready[g] != 0; };
    for (const auto& hash : chain.pages()) {
        read_page(hash, ready);
        bool can_extend = published.append(present);
        if (projected) {
            can_extend = projected->append([&](std::size_t g) { return present(g) || pending({hash, g}); });
        }
        if (!can_extend) break;
    }
    kv::SearchResult result{.ready_tokens = published.matched_pages() * index_->page_size};
    if (projected) result.potential_tokens = static_cast<std::int64_t>(projected->matched_pages() * index_->page_size);
    return result;
}

// 只复制一个哈希下各缓存组的就绪标记，随即归还索引锁；锁忙时近似视为未命中。
void PrefixManager::read_page(const BlockHash& hash, std::span<std::uint8_t> ready) const {
    std::unique_lock lock(index_->mutex, std::try_to_lock);
    if (!lock) {
        std::ranges::fill(ready, 0);
        return;
    }
    const auto it = index_->entries.find(hash);
    for (std::size_t g = 0; g < ready.size(); ++g) {
        ready[g] = it != index_->entries.end() && it->second.slots[g].key;
    }
}

// 返回本实例配置的缓存组数。
std::size_t PrefixManager::group_count() const { return index_->groups.size(); }

// 返回本实例不可变的缓存组配置视图。
std::span<const CacheGroup> PrefixManager::groups() const { return index_->groups; }

// 按固定的组布局检查发布边界。
bool PrefixManager::can_publish(std::size_t end, std::size_t group_id) const {
    const auto& index = *index_;
    return group_id < index.groups.size() && index.valid_end(end, index.groups[group_id]);
}

// 将整份资源登记在指定页末的组槽中。
bool PrefixManager::publish(const BlockHashChain& chain, PrefixResource resource) {
    auto& index = *index_;
    if (!index.valid_end(resource.end, index.groups.at(resource.group_id)) || resource.pages.empty()) return false;
    const auto page_count = resource.end / index.page_size;
    if (page_count > chain.pages().size()) return false;

    const BlockHash* parent = page_count > 1 ? &chain.pages()[page_count - 2] : nullptr;
    std::lock_guard lock(index.mutex);
    return index.insert_slot(chain.pages()[page_count - 1], std::move(resource), parent).second;
}

// 在同一把索引锁内匹配最长可恢复前缀，仅在严格超过 min_tokens 时取得所需槽位引用。
PrefixMatch PrefixManager::match_and_pin(const BlockHashChain& chain, std::size_t min_tokens) {
    auto& index = *index_;
    std::lock_guard lock(index.mutex);
    const auto path = index.match_path(chain.pages());
    const auto matched_tokens = path.size() * index.page_size;
    if (matched_tokens <= min_tokens) return {};

    PrefixPin pin;
    for (std::size_t g = 0; g < index.groups.size(); ++g) {
        const auto needed = index.groups[g].required_pages(path.size(), index.page_size);
        for (auto i = path.size() - needed; i < path.size(); ++i) pin.slots_.push_back(&path[i]->slots[g]);
    }
    pin.acquire(index_);
    return {matched_tokens, std::move(pin)};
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

// 发布并取得原槽位或新槽位的引用。
PrefixPublishResult PrefixManager::publish_and_pin(const PrefixKey& key, PrefixResource resource,
                                                   std::optional<BlockHash> parent) {
    if (!valid_publication(key, resource)) return {};
    auto& index = *index_;
    std::lock_guard lock(index.mutex);
    auto [slot, accepted] = index.insert_slot(key.hash, std::move(resource), parent ? &*parent : nullptr);
    PrefixPin pin;
    pin.slots_.push_back(slot);
    pin.acquire(index_);
    return {accepted, std::move(pin)};
}

// 返回指定缓存组策略当前可直接淘汰的槽位数。
std::size_t PrefixManager::evictable_count(std::size_t group_id) const {
    auto& index = *index_;
    std::lock_guard lock(index.mutex);
    return index.policies.at(group_id)->evictable_count();
}

// 每次移除一个完整的组槽，将其物理页列表一并交回调用方。
std::vector<PrefixResource> PrefixManager::evict(std::size_t group_id, std::size_t count) {
    auto& index = *index_;
    std::lock_guard lock(index.mutex);
    auto& policy = *index.policies.at(group_id);
    std::vector<PrefixResource> removed;
    while (removed.size() < count) {
        const auto victim = policy.pop_victim();
        if (!victim) break;
        auto entry = index.entries.find(*victim);
        auto& slot = entry->second.slots[group_id];
        removed.push_back(std::move(slot.resource));
        slot.key = nullptr;
        slot.evictable = false;
        if (auto* parent = std::exchange(slot.parent, nullptr)) {
            --parent->children;
            index.sync_evictable(*parent);
        }
        // 多个组共用一个哈希条目，最后一个槽清空后才删除条目。
        if (std::ranges::none_of(entry->second.slots, [](const auto& s) { return s.key; })) {
            index.entries.erase(entry);
        }
    }
    return removed;
}

}  // namespace laoyao::infer
