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

namespace {

bool all_pages_in_pools(std::span<const PhysicalPage> pages, std::span<const PoolId> allowed_pools) {
    return !pages.empty() && std::ranges::all_of(pages, [allowed_pools](const PhysicalPage& p) {
               return std::ranges::find(allowed_pools, p.pool_id) != allowed_pools.end();
           });
}

}  // namespace

// 沿哈希链找到所有组都能恢复的最远页末，返回截至该位置的条目序列。
std::vector<PrefixEntry*> PrefixIndex::match_path(std::span<const BlockHash> hashes,
                                                  std::span<const PoolId> allowed_pools) {
    std::vector<PrefixEntry*> path;
    PrefixLength length(groups, page_size);
    for (const auto& hash : hashes) {
        auto it = entries.find(hash);
        auto* entry = it == entries.end() ? nullptr : &it->second;
        if (!length.append([&](std::size_t g) {
                if (!entry || !entry->slots[g].key) return false;
                return allowed_pools.empty() || all_pages_in_pools(entry->slots[g].resource.pages, allowed_pools);
            })) {
            break;
        }
        path.push_back(entry);
    }
    path.resize(length.matched_pages());
    return path;
}

// 槽位淘汰或降级资格发生翻转时，通知所属缓存组的淘汰策略。
void PrefixIndex::sync_evictable(PrefixSlot& slot) {
    const auto g = slot.resource.group_id;
    const bool now_evictable = groups[g].can_evict(slot.pins, slot.children);
    if (slot.evictable != now_evictable) {
        slot.evictable = now_evictable;
        if (now_evictable) {
            policies[g]->on_evictable(*slot.key);
        } else {
            policies[g]->on_protected(*slot.key);
        }
    }
    const bool now_demotable = (slot.pins == 0);
    if (slot.demotable != now_demotable) {
        slot.demotable = now_demotable;
        if (now_demotable) {
            policies[g]->on_demotable(*slot.key);
        } else {
            policies[g]->on_demote_protected(*slot.key);
        }
    }
}

// 增加一次 pin，同步保护状态，按需通知策略发生访问。
void PrefixIndex::acquire(PrefixSlot& slot, bool record_access) {
    ++slot.pins;
    sync_evictable(slot);
    if (record_access) policies[slot.resource.group_id]->on_access(*slot.key);
}

// 归还一次 pin，满足组件淘汰条件时恢复淘汰资格。
void PrefixIndex::release(PrefixSlot& slot) {
    --slot.pins;
    sync_evictable(slot);
}

}  // namespace detail

namespace {

// 在已持锁的前提下摘除条目中的一个已发布槽位，并同步父节点子页计数与条目回收。
PrefixResource detach_slot(detail::PrefixIndex& index,
                           std::unordered_map<BlockHash, detail::PrefixEntry, BlockHashHasher>::iterator entry,
                           std::size_t group_id) {
    auto& slot = entry->second.slots[group_id];
    auto removed = std::move(slot.resource);
    slot.key = nullptr;
    slot.evictable = false;
    slot.demotable = false;
    if (auto* parent = std::exchange(slot.parent, nullptr)) {
        --parent->children;
        index.sync_evictable(*parent);
    }
    // 多个组共用一个哈希条目，最后一个槽清空后才删除条目。
    if (std::ranges::none_of(entry->second.slots, [](const auto& s) { return s.key; })) {
        index.entries.erase(entry);
    }
    return removed;
}

}  // namespace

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
PrefixMatch PrefixManager::match_and_pin(const BlockHashChain& chain, std::size_t min_tokens,
                                         std::span<const PoolId> allowed_pools) {
    return match_and_pin(chain.pages(), min_tokens, allowed_pools);
}

PrefixMatch PrefixManager::match_and_pin(std::span<const BlockHash> page_hashes, std::size_t min_tokens,
                                         std::span<const PoolId> allowed_pools) {
    auto& index = *index_;
    std::lock_guard lock(index.mutex);
    const auto path = index.match_path(page_hashes, allowed_pools);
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

std::vector<std::size_t> PrefixManager::match_tokens_by_pools(
    const BlockHashChain& chain, std::span<const std::span<const PoolId>> pool_sets) const {
    const auto n = pool_sets.size();
    std::vector<std::size_t> hits(n, 0);
    if (n == 0 || chain.pages().empty()) return hits;

    auto& index = *index_;
    std::vector<detail::PrefixLength> lengths;
    lengths.reserve(n);
    for (std::size_t k = 0; k < n; ++k) lengths.emplace_back(index.groups, index.page_size);
    std::vector<std::uint8_t> alive(n, 1);
    std::size_t active = n;

    {
        std::lock_guard lock(index.mutex);
        for (const auto& hash : chain.pages()) {
            const auto it = index.entries.find(hash);
            const auto* entry = it == index.entries.end() ? nullptr : &it->second;
            for (std::size_t k = 0; k < n; ++k) {
                if (!alive[k]) continue;
                const auto allowed = pool_sets[k];
                const bool ok = lengths[k].append([&](std::size_t g) {
                    return entry && entry->slots[g].key &&
                           (allowed.empty() || detail::all_pages_in_pools(entry->slots[g].resource.pages, allowed));
                });
                if (!ok) {
                    alive[k] = 0;
                    --active;
                }
            }
            if (active == 0) break;
        }
    }

    for (std::size_t k = 0; k < n; ++k) hits[k] = lengths[k].matched_pages() * index.page_size;
    return hits;
}

// 只查指定哈希的组槽，并在索引锁内取得引用；allowed_pools 非空时校验全部物理页均落在该集合内。
PrefixPin PrefixManager::pin_ready(const PrefixKey& key, std::span<const PoolId> allowed_pools) {
    auto& index = *index_;
    if (key.group_id >= index.groups.size()) return {};
    std::lock_guard lock(index.mutex);
    auto it = index.entries.find(key.hash);
    if (it == index.entries.end()) return {};
    auto& slot = it->second.slots[key.group_id];
    if (!slot.key) return {};
    if (!allowed_pools.empty() && !detail::all_pages_in_pools(slot.resource.pages, allowed_pools)) return {};
    PrefixPin pin;
    pin.slots_.push_back(&slot);
    pin.acquire(index_);
    return pin;
}

bool PrefixManager::contains(const PrefixKey& key) const {
    auto& index = *index_;
    if (key.group_id >= index.groups.size()) return false;
    std::lock_guard lock(index.mutex);
    const auto it = index.entries.find(key.hash);
    return it != index.entries.end() && it->second.slots[key.group_id].key;
}

// 后台迁址专用锁页：仅在当前无活跃 pin（pins == 0）时加 pin，且不刷新 LRU 访问时间。
PrefixPin PrefixManager::pin_for_migration(const PrefixKey& key) {
    auto& index = *index_;
    if (key.group_id >= index.groups.size()) return {};
    std::lock_guard lock(index.mutex);
    auto it = index.entries.find(key.hash);
    if (it == index.entries.end()) return {};
    auto& slot = it->second.slots[key.group_id];
    if (!slot.key || slot.pins != 0) return {};
    PrefixPin pin;
    pin.slots_.push_back(&slot);
    pin.acquire(index_, /*record_access=*/false);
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

// 返回指定缓存组策略当前可直接淘汰的槽位数；提供 pool 时仅统计该物理池上的可淘汰槽位。
std::size_t PrefixManager::evictable_count(std::size_t group_id, std::optional<PoolId> pool) const {
    auto& index = *index_;
    std::lock_guard lock(index.mutex);
    const auto& policy = *index.policies.at(group_id);
    return pool ? policy.evictable_count(*pool) : policy.evictable_count();
}

std::size_t PrefixManager::unpinned_count(std::size_t group_id, PoolId pool) const {
    auto& index = *index_;
    std::lock_guard lock(index.mutex);
    return index.policies.at(group_id)->demotable_count(pool);
}

// 每次移除一个完整的组槽，将其物理页列表一并交回调用方。
std::vector<PrefixResource> PrefixManager::evict(std::size_t group_id, std::size_t count, std::optional<PoolId> pool) {
    auto& index = *index_;
    std::lock_guard lock(index.mutex);
    auto& policy = *index.policies.at(group_id);
    std::vector<PrefixResource> removed;
    while (removed.size() < count) {
        const auto victim = pool ? policy.pop_victim(*pool) : policy.pop_victim();
        if (!victim) break;
        auto entry = index.entries.find(*victim);
        if (entry == index.entries.end() || !entry->second.slots[group_id].key) continue;
        removed.push_back(detach_slot(index, entry, group_id));
    }
    return removed;
}

// 按指定键精准淘汰一个当前可淘汰的组槽，同时从策略中摘除该键。
std::optional<PrefixResource> PrefixManager::evict_key(const PrefixKey& key) {
    auto& index = *index_;
    if (key.group_id >= index.groups.size()) return std::nullopt;
    std::lock_guard lock(index.mutex);
    auto entry = index.entries.find(key.hash);
    if (entry == index.entries.end()) return std::nullopt;
    auto& slot = entry->second.slots[key.group_id];
    if (!slot.key || !slot.evictable) return std::nullopt;
    index.policies[key.group_id]->on_erase(*slot.key);
    return detach_slot(index, entry, key.group_id);
}

// 原地替换无 pin 槽位的物理页位置并同步策略池分桶，不破坏父子保护链；存在活跃 pin 时拒绝迁址。
std::optional<std::vector<PhysicalPage>> PrefixManager::relocate(const PrefixKey& key,
                                                                 std::vector<PhysicalPage> new_pages) {
    auto& index = *index_;
    if (key.group_id >= index.groups.size() || new_pages.empty()) return std::nullopt;
    std::lock_guard lock(index.mutex);
    auto entry = index.entries.find(key.hash);
    if (entry == index.entries.end()) return std::nullopt;
    auto& slot = entry->second.slots[key.group_id];
    if (!slot.key || slot.pins != 0) return std::nullopt;
    auto old_pages = std::exchange(slot.resource.pages, std::move(new_pages));
    index.policies[key.group_id]->on_relocate(*slot.key, slot.resource);
    return old_pages;
}

// 仅在 sole_pin 为该槽位唯一 pin（pins == 1）时原子原地切址并释放该 pin，避免改写其他活跃读者的 PrefixPin 视图。
std::optional<std::vector<PhysicalPage>> PrefixManager::relocate(PrefixPin& sole_pin,
                                                                 std::vector<PhysicalPage> new_pages) {
    auto& index = *index_;
    if (sole_pin.index_ != index_ || sole_pin.slots_.size() != 1 || new_pages.empty()) return std::nullopt;
    std::lock_guard lock(index.mutex);
    auto* slot = sole_pin.slots_.front();
    if (!slot || !slot->key || slot->pins != 1) return std::nullopt;
    const auto group_id = slot->resource.group_id;
    auto old_pages = std::exchange(slot->resource.pages, std::move(new_pages));
    index.policies[group_id]->on_relocate(*slot->key, slot->resource);
    index.release(*slot);
    sole_pin.slots_.clear();
    sole_pin.index_.reset();
    return old_pages;
}

// 透传容量与层级元数据给指定缓存组的 EvictionPolicy，产出水位驱逐决策。
WatermarkDecision PrefixManager::plan_watermark(std::size_t group_id, std::span<const PoolCapacity> caps,
                                                std::span<const PoolMeta> metas) const {
    auto& index = *index_;
    std::lock_guard lock(index.mutex);
    return index.policies.at(group_id)->plan_watermark(caps, metas);
}

}  // namespace laoyao::infer
