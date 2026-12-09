#include "kv_manager/prefix_manager/eviction_policy/eviction_policy.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace laoyao::infer {
namespace {

std::vector<PoolId> page_pools_of(const PrefixResource& resource) {
    std::vector<PoolId> pools;
    pools.reserve(resource.pages.size());
    for (const auto& page : resource.pages) pools.push_back(page.pool_id);
    return pools;
}

std::vector<PoolId> unique_pools_of(std::span<const PoolId> page_pools) {
    std::vector<PoolId> pools;
    pools.reserve(page_pools.size());
    for (const PoolId pool : page_pools) {
        if (std::ranges::find(pools, pool) == pools.end()) pools.push_back(pool);
    }
    return pools;
}

void validate_watermark_config(const WatermarkConfig& cfg) {
    auto valid_pair = [](double low, double high) {
        return !std::isnan(low) && !std::isnan(high) && low >= 0.0 && low <= high && high <= 1.0;
    };
    if (!valid_pair(cfg.hbm_low_watermark, cfg.hbm_high_watermark) ||
        !valid_pair(cfg.dram_low_watermark, cfg.dram_high_watermark)) {
        throw std::invalid_argument("watermark thresholds must satisfy 0 <= low <= high <= 1");
    }
}

// 按池分桶的 LRU 策略：维护全局及各 PoolId 的可淘汰有序集合，支持按池精准淘汰与迁址更新。
class LruEvictionPolicy : public EvictionPolicy {
public:
    void on_insert(const BlockHash& key, const PrefixResource& resource) override {
        auto page_pools = page_pools_of(resource);
        auto unique_pools = unique_pools_of(page_pools);
        entries_.emplace(
            key, Entry{++clock_, std::move(page_pools), std::move(unique_pools), false, false, std::nullopt, {}, {}});
    }

    void on_access(const BlockHash& key) override {
        auto it = entries_.find(key);
        if (it == entries_.end()) return;
        const bool was_evictable = it->second.is_evictable;
        const bool was_demotable = it->second.is_demotable;
        if (was_evictable) remove_from_evictable(it);
        if (was_demotable) remove_from_demotable(it);
        it->second.last_used = ++clock_;
        if (was_evictable) add_to_evictable(it);
        if (was_demotable) add_to_demotable(it);
    }

    void on_relocate(const BlockHash& key, const PrefixResource& new_resource) override {
        auto it = entries_.find(key);
        if (it == entries_.end()) return;
        const bool was_evictable = it->second.is_evictable;
        const bool was_demotable = it->second.is_demotable;
        if (was_evictable) remove_from_evictable(it);
        if (was_demotable) remove_from_demotable(it);
        it->second.page_pools = page_pools_of(new_resource);
        it->second.unique_pools = unique_pools_of(it->second.page_pools);
        if (was_evictable) add_to_evictable(it);
        if (was_demotable) add_to_demotable(it);
    }

    void on_evictable(const BlockHash& key) override {
        auto it = entries_.find(key);
        if (it == entries_.end() || it->second.is_evictable) return;
        add_to_evictable(it);
    }

    void on_protected(const BlockHash& key) override {
        auto it = entries_.find(key);
        if (it == entries_.end() || !it->second.is_evictable) return;
        remove_from_evictable(it);
    }

    void on_demotable(const BlockHash& key) override {
        auto it = entries_.find(key);
        if (it == entries_.end() || it->second.is_demotable) return;
        add_to_demotable(it);
    }

    void on_demote_protected(const BlockHash& key) override {
        auto it = entries_.find(key);
        if (it == entries_.end() || !it->second.is_demotable) return;
        remove_from_demotable(it);
    }

    void on_erase(const BlockHash& key) override {
        auto it = entries_.find(key);
        if (it == entries_.end()) return;
        if (it->second.is_evictable) remove_from_evictable(it);
        if (it->second.is_demotable) remove_from_demotable(it);
        entries_.erase(it);
    }

    std::optional<BlockHash> pop_victim() override {
        if (evictable_.empty()) return std::nullopt;
        const BlockHash victim = *evictable_.begin()->second;
        on_erase(victim);
        return victim;
    }

    std::optional<BlockHash> pop_victim(PoolId pool) override {
        const auto pit = evictable_by_pool_.find(pool);
        if (pit == evictable_by_pool_.end() || pit->second.empty()) return std::nullopt;
        const BlockHash victim = *pit->second.begin()->second;
        on_erase(victim);
        return victim;
    }

    std::size_t evictable_count() const override { return evictable_.size(); }

    std::size_t evictable_count(PoolId pool) const override {
        const auto pit = evictable_by_pool_.find(pool);
        return pit == evictable_by_pool_.end() ? 0 : pit->second.size();
    }

    std::size_t demotable_count(PoolId pool) const override {
        const auto pit = demotable_by_pool_.find(pool);
        return pit == demotable_by_pool_.end() ? 0 : pit->second.size();
    }

protected:
    using EvictableSet = std::set<std::pair<std::uint64_t, const BlockHash*>>;

    const EvictableSet* pool_evictable_set(PoolId pool) const {
        const auto pit = evictable_by_pool_.find(pool);
        return pit == evictable_by_pool_.end() ? nullptr : &pit->second;
    }

    const EvictableSet* pool_demotable_set(PoolId pool) const {
        const auto pit = demotable_by_pool_.find(pool);
        return pit == demotable_by_pool_.end() ? nullptr : &pit->second;
    }

    const std::vector<PoolId>* entry_page_pools(const BlockHash& key) const {
        const auto it = entries_.find(key);
        return it == entries_.end() ? nullptr : &it->second.page_pools;
    }

private:
    struct Entry {
        std::uint64_t last_used = 0;
        std::vector<PoolId> page_pools{};    // 保留按物理页频次的池列表（用于精确扣减多页槽容量）。
        std::vector<PoolId> unique_pools{};  // 去重后的池列表（用于按池分桶登记，避免同池重复挂桶）。
        bool is_evictable = false;
        bool is_demotable = false;
        std::optional<EvictableSet::iterator> global_pos;
        std::vector<std::pair<PoolId, EvictableSet::iterator>> pool_positions{};
        std::vector<std::pair<PoolId, EvictableSet::iterator>> demote_positions{};
    };

    using EntryMap = std::unordered_map<BlockHash, Entry, BlockHashHasher>;

    void add_to_evictable(EntryMap::iterator it) {
        it->second.global_pos = evictable_.emplace(it->second.last_used, &it->first).first;
        it->second.pool_positions.clear();
        it->second.pool_positions.reserve(it->second.unique_pools.size());
        for (const PoolId pool : it->second.unique_pools) {
            auto pos = evictable_by_pool_[pool].emplace(it->second.last_used, &it->first).first;
            it->second.pool_positions.emplace_back(pool, pos);
        }
        it->second.is_evictable = true;
    }

    void remove_from_evictable(EntryMap::iterator it) {
        if (!it->second.is_evictable) return;
        if (it->second.global_pos) {
            evictable_.erase(*it->second.global_pos);
            it->second.global_pos.reset();
        }
        for (const auto& [pool, pos] : it->second.pool_positions) {
            if (auto pit = evictable_by_pool_.find(pool); pit != evictable_by_pool_.end()) {
                pit->second.erase(pos);
            }
        }
        it->second.pool_positions.clear();
        it->second.is_evictable = false;
    }

    void add_to_demotable(EntryMap::iterator it) {
        it->second.demote_positions.clear();
        it->second.demote_positions.reserve(it->second.unique_pools.size());
        for (const PoolId pool : it->second.unique_pools) {
            auto pos = demotable_by_pool_[pool].emplace(it->second.last_used, &it->first).first;
            it->second.demote_positions.emplace_back(pool, pos);
        }
        it->second.is_demotable = true;
    }

    void remove_from_demotable(EntryMap::iterator it) {
        if (!it->second.is_demotable) return;
        for (const auto& [pool, pos] : it->second.demote_positions) {
            if (auto pit = demotable_by_pool_.find(pool); pit != demotable_by_pool_.end()) {
                pit->second.erase(pos);
            }
        }
        it->second.demote_positions.clear();
        it->second.is_demotable = false;
    }

    std::uint64_t clock_ = 0;
    EntryMap entries_;
    EvictableSet evictable_;
    std::unordered_map<PoolId, EvictableSet> evictable_by_pool_;
    std::unordered_map<PoolId, EvictableSet> demotable_by_pool_;
};

// 支持 HBM / 共享 DRAM 高低水位滞回驱逐的 LRU 策略：先处理 DRAM 超水位 Drop，再处理 HBM 超水位 Demote/Drop。
class WatermarkLruPolicy final : public LruEvictionPolicy {
public:
    explicit WatermarkLruPolicy(WatermarkConfig config) : config_(config) { validate_watermark_config(config_); }

    WatermarkDecision plan_watermark(std::span<const PoolCapacity> caps,
                                     std::span<const PoolMeta> metas) const override {
        WatermarkDecision decision;
        const std::size_t n = std::min(caps.size(), metas.size());
        if (n == 0) return decision;

        std::vector<std::size_t> used(n, 0);
        std::vector<std::size_t> avail(n, 0);
        for (PoolId p = 0; p < n; ++p) {
            used[p] = caps[p].used();
            avail[p] = caps[p].available();
        }

        std::unordered_set<BlockHash, BlockHashHasher> chosen;
        auto pick_drop_on = [&](PoolId pool) -> bool {
            if (decision.drops.size() >= config_.max_drop_per_step) return false;
            const auto* set = pool_evictable_set(pool);
            if (!set) return false;
            for (const auto& [_, key_ptr] : *set) {
                if (chosen.contains(*key_ptr)) continue;
                const auto* pools_ptr = entry_page_pools(*key_ptr);
                std::vector<PoolId> src_pools = pools_ptr ? *pools_ptr : std::vector<PoolId>{pool};
                chosen.insert(*key_ptr);
                // 按物理页频次同步扣减整槽在所有关联池上的已用计数（含同池多页分片）。
                for (const PoolId sp : src_pools) {
                    if (sp < n) {
                        if (used[sp] > 0) --used[sp];
                        ++avail[sp];
                    }
                }
                decision.drops.push_back({*key_ptr, std::move(src_pools), {}});
                return true;
            }
            return false;
        };

        // 阶段 1：检查各 HostDRAM 池是否超过高水位，按 LRU 选出最冷页 Drop 至低水位。
        for (PoolId p = 0; p < n; ++p) {
            if (metas[p].tier != PoolTier::HostDRAM || caps[p].total == 0) continue;
            const double ratio = static_cast<double>(used[p]) / static_cast<double>(caps[p].total);
            if (ratio <= config_.dram_high_watermark) continue;
            const auto target_used =
                static_cast<std::size_t>(std::floor(config_.dram_low_watermark * static_cast<double>(caps[p].total)));
            while (used[p] > target_used && pick_drop_on(p)) {}
        }

        // 阶段 2：检查各 DeviceHBM 池是否超过高水位，有配对 DRAM 池时平滑 Demote，无配对池时直接 Drop。
        for (PoolId p = 0; p < n; ++p) {
            if (metas[p].tier != PoolTier::DeviceHBM || caps[p].total == 0) continue;
            const double ratio = static_cast<double>(used[p]) / static_cast<double>(caps[p].total);
            if (ratio <= config_.hbm_high_watermark) continue;
            const auto target_used =
                static_cast<std::size_t>(std::floor(config_.hbm_low_watermark * static_cast<double>(caps[p].total)));

            if (metas[p].demote_pool && *metas[p].demote_pool < n) {
                // Demote 仅迁址不删节点，所有无 pin 的 HBM 槽（含完整前缀链非叶节点）均可安全降级至共享 DRAM。
                const auto* set = pool_demotable_set(p);
                if (!set) continue;
                for (const auto& [_, key_ptr] : *set) {
                    if (used[p] <= target_used || decision.demotions.size() >= config_.max_demote_per_step) break;
                    if (chosen.contains(*key_ptr)) continue;

                    const auto* pools_ptr = entry_page_pools(*key_ptr);
                    if (!pools_ptr || pools_ptr->empty()) continue;

                    // 规整整槽全部源池对应的目标池：tp_shared=true 时多 HBM 副本折叠为单份共享 DRAM 页。
                    std::vector<PoolId> src_pools = *pools_ptr;
                    std::vector<PoolId> dst_pools;
                    dst_pools.reserve(src_pools.size());
                    std::vector<std::size_t> dst_need(n, 0);
                    bool can_demote = true;
                    for (const PoolId sp : src_pools) {
                        if (sp >= n || metas[sp].tier != PoolTier::DeviceHBM || !metas[sp].demote_pool ||
                            *metas[sp].demote_pool >= n) {
                            can_demote = false;
                            break;
                        }
                        const PoolId dp = *metas[sp].demote_pool;
                        if (metas[dp].tp_shared && dst_need[dp] > 0) continue;
                        dst_pools.push_back(dp);
                        ++dst_need[dp];
                    }
                    if (!can_demote || dst_pools.empty()) continue;

                    // 若目标 DRAM 池余量不足，按叶优先淘汰更冷的 DRAM 页腾位，防止新冷页无处降级。
                    bool has_space = true;
                    for (PoolId dp = 0; dp < n; ++dp) {
                        while (avail[dp] < dst_need[dp]) {
                            if (!pick_drop_on(dp)) {
                                has_space = false;
                                break;
                            }
                        }
                        if (!has_space) break;
                    }
                    if (!has_space) continue;

                    chosen.insert(*key_ptr);
                    for (const PoolId sp : src_pools) {
                        if (used[sp] > 0) --used[sp];
                        ++avail[sp];
                    }
                    for (const PoolId dp : dst_pools) {
                        --avail[dp];
                        ++used[dp];
                    }
                    decision.demotions.push_back({*key_ptr, std::move(src_pools), std::move(dst_pools)});
                }
            } else {
                while (used[p] > target_used && pick_drop_on(p)) {}
            }
        }
        return decision;
    }

private:
    WatermarkConfig config_;
};

}  // namespace

std::unique_ptr<EvictionPolicy> make_lru_eviction_policy() { return std::make_unique<LruEvictionPolicy>(); }

std::unique_ptr<EvictionPolicy> make_watermark_lru_policy(WatermarkConfig config) {
    return std::make_unique<WatermarkLruPolicy>(config);
}

}  // namespace laoyao::infer
