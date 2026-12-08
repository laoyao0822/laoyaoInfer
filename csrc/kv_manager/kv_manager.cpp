#include "kv_manager/kv_manager.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace laoyao::infer {

// 空链只计算一次根哈希，每个新请求从同一命名空间和页大小开始。
KVManager::KVManager(KVLayout layout, KVObserver* observer)
    : empty_chain_(layout.page_size, layout.cache_namespace),
      allocator_(layout.pool_sizes, layout.pool_metas),
      prefixes_(layout.page_size, std::move(layout.groups), std::move(layout.policy_factory)),
      pool_map_(detail::KVPoolMap::build(prefixes_.group_count(), layout.pool_sizes.size(),
                                         std::move(layout.group_pools), allocator_.metas())),
      observer_(observer),
      migration_rollback_(std::make_shared<MigrationLease::RollbackBridge>(MigrationLease::RollbackBridge{
          [this](std::span<const PhysicalPage> pages) {
              if (has_pools()) release_physical_pages(pages);
          },
      })) {}

void KVManager::acquire_physical_pages(std::span<const PhysicalPage> pages) {
    for (const auto& page : pages) allocator_.acquire(page.pool_id, {&page.page_id, 1});
}

void KVManager::release_physical_pages(std::span<const PhysicalPage> pages) {
    for (const auto& page : pages) allocator_.release(page.pool_id, {&page.page_id, 1});
}

void KVManager::apply_prefix_resource(RequestKV& req, const PrefixResource& resource) {
    if (resource.group_id >= req.groups.size()) return;
    const auto result = req.groups[resource.group_id].apply_prefix(resource.end, resource.pages, req.page_size());
    if (!has_pools()) return;
    if (result.retained) acquire_physical_pages(resource.pages);
    if (!result.replaced.empty()) release_physical_pages(result.replaced);
}

void KVManager::sync_pending_ready(RequestKV& req) {
    const auto& pending = req.grant.pending;
    if (!pending) return;
    for (std::size_t i = 0; i < pending->size(); ++i) {
        if (pending->produces(i)) continue;
        const auto& segment = (*pending)[i];
        if (segment.state == PendingKV::State::Ready && segment.pin.size() > 0) {
            apply_prefix_resource(req, segment.pin[0]);
        }
    }
}

void KVManager::trim_request(RequestKV& req, std::size_t confirmed_tokens) {
    if (confirmed_tokens > req.confirmed_tokens) req.confirmed_tokens = confirmed_tokens;
    for (std::size_t g = 0; g < req.groups.size(); ++g) {
        const auto freed = req.groups[g].trim(req.confirmed_tokens, req.page_size());
        if (has_pools() && !freed.empty()) release_physical_pages(freed);
        const auto base = req.groups[g].slot_base();
        std::erase_if(req.published_pins[g], [base](const auto& item) { return item.first < base; });
    }
}

void KVManager::release_request(const std::string& request_id) {
    const auto it = requests_.find(request_id);
    if (it == requests_.end()) return;
    if (has_pools()) release_physical_pages(it->second.take_all_pages());
    requests_.erase(it);
}

std::vector<std::vector<PoolId>> KVManager::resolve_target_pools(std::span<const PoolId> target_pools,
                                                                 std::span<const std::size_t> missing) const {
    const auto group_count = missing.size();
    std::vector<std::vector<PoolId>> per_group(group_count);

    if (target_pools.empty()) {
        for (std::size_t g = 0; g < group_count; ++g) {
            if (missing[g] == 0) continue;
            const auto defaults = pool_map_.alloc_pools_of(g);
            if (defaults.empty()) throw std::logic_error("cache group has no DeviceHBM pool configured");
            const auto domain0 = allocator_.meta(defaults.front()).domain_id;
            if (std::ranges::any_of(defaults, [this, domain0](PoolId p) { return allocator_.meta(p).domain_id != domain0; })) {
                throw std::invalid_argument("target_pools is required when cache group spans multiple HBM domains");
            }
            per_group[g].assign(defaults.begin(), defaults.end());
        }
        return per_group;
    }

    std::unordered_set<PoolId> requested;
    requested.reserve(target_pools.size());
    for (const PoolId pool : target_pools) {
        if (pool >= allocator_.pool_count()) throw std::out_of_range("target_pool out of range");
        if (!requested.insert(pool).second) throw std::invalid_argument("duplicate pool in target_pools");
    }

    for (std::size_t g = 0; g < group_count; ++g) {
        if (missing[g] == 0) continue;
        for (const PoolId pool : pool_map_.pools_of(g)) {
            if (requested.contains(pool)) per_group[g].push_back(pool);
        }
        if (per_group[g].empty()) {
            throw std::invalid_argument("target_pools does not cover cache group " + std::to_string(g));
        }
    }
    return per_group;
}

bool KVManager::can_evict_shortfalls(std::span<const std::size_t> counts) const {
    for (PoolId pool = 0; pool < counts.size(); ++pool) {
        const auto cap = allocator_.capacity(pool);
        if (counts[pool] <= cap.available()) continue;
        if (counts[pool] > cap.total - cap.reserved) return false;
        if (std::ranges::none_of(pool_map_.groups_of(pool),
                                 [this, pool](std::size_t g) { return prefixes_.evictable_count(g, pool) > 0; })) {
            return false;
        }
    }
    return true;
}

// 为指定物理池按池精准淘汰关联缓存组并归还索引物理引用，力争新腾出至少 target_pages 个空闲页。
std::size_t KVManager::evict(PoolId pool, std::size_t target_pages) {
    const auto groups = pool_map_.groups_of(pool);
    if (target_pages == 0) return 0;
    const auto initial_free = allocator_.capacity(pool).free;
    while (allocator_.capacity(pool).free - initial_free < target_pages) {
        bool progress = false;
        for (const auto group_id : groups) {
            auto evicted = prefixes_.evict(group_id, 1, pool);
            if (evicted.empty()) continue;
            progress = true;
            for (const auto& resource : evicted) release_physical_pages(resource.pages);
            if (allocator_.capacity(pool).free - initial_free >= target_pages) break;
        }
        if (!progress) break;
    }
    return allocator_.capacity(pool).free - initial_free;
}

// 先走快路径预留；余量不足时预检各缺口池可达性，再按池调用 evict() 腾出缺口并重试预留。
std::optional<ReservationId> KVManager::try_reserve(std::span<const std::size_t> counts) {
    if (auto reservation = allocator_.try_reserve(counts)) return reservation;
    if (!can_evict_shortfalls(counts)) return std::nullopt;
    for (PoolId pool = 0; pool < counts.size(); ++pool) {
        const auto cap = allocator_.capacity(pool);
        const auto available = cap.available();
        if (counts[pool] > available && evict(pool, counts[pool] - available) < counts[pool] - available) {
            return std::nullopt;
        }
    }
    return allocator_.try_reserve(counts);
}

// 两种长度共用已发布页的读数。启用预测时，另计仍在生产中的槽位。
std::vector<kv::SearchResult> KVManager::search(std::span<const Request> requests, bool include_potential) const {
    std::vector<kv::SearchResult> results;
    if (requests.empty()) return results;
    results.reserve(requests.size());
    PrefixManager::PendingLookup pending;
    if (include_potential && producers_->has_pending()) {
        pending = [&](const PrefixKey& key) { return producers_->contains(key); };
    }
    for (const auto& request : requests) {
        auto chain = empty_chain_;
        chain.extend(request.token_ids);
        auto result = prefixes_.search(chain, pending);
        if (include_potential && !pending) result.potential_tokens = static_cast<std::int64_t>(result.ready_tokens);
        results.push_back(result);
    }
    return results;
}

std::vector<std::size_t> KVManager::prefix_hits_by_pools(std::span<const std::int32_t> token_ids,
                                                         std::span<const std::span<const PoolId>> pool_sets) const {
    for (const auto pools : pool_sets) {
        for (const PoolId p : pools) {
            if (p >= allocator_.pool_count()) throw std::out_of_range("pool_id out of range in prefix_hits_by_pools");
        }
    }
    if (pool_sets.empty()) return {};
    if (token_ids.size() < empty_chain_.page_size()) return std::vector<std::size_t>(pool_sets.size(), 0);
    auto chain = empty_chain_;
    chain.extend(token_ids);
    return prefixes_.match_tokens_by_pools(chain, pool_sets);
}

// 输入只追加。预先检查可以让整批无效申请在接收任何物理页回报之前返回。
void KVManager::validate_requests(std::span<const Request> requests, std::span<const std::string> released) const {
    for (const auto& request : requests) {
        for (const PoolId p : request.allowed_pools) {
            if (p >= allocator_.pool_count()) throw std::out_of_range("allowed_pool out of range");
        }
        if (std::ranges::find(released, request.request_id) == released.end()) {
            if (auto local = requests_.find(request.request_id); local != requests_.end()) {
                if (request.token_ids.size() / empty_chain_.page_size() < local->second.chain.pages().size()) {
                    throw std::invalid_argument("a prefix hash chain cannot shrink");
                }
            }
        }
        for (std::size_t i = 0; i < request.targets.size(); ++i) {
            const auto& target = request.targets[i];
            if (target.end > request.token_ids.size() || !prefixes_.can_publish(target.end, target.group_id))
                throw std::invalid_argument("invalid KV target boundary");
            if (std::ranges::any_of(target.after, [i](auto index) { return index >= i; }))
                throw std::invalid_argument("KV inputs must precede their target");
        }
    }
}

// 同一轮刚发布的页与刚回收的旧页立即可见，新请求先 pin 热前缀再按需触发水位降级。
KVManager::BatchResult KVManager::exchange(std::span<const Request> requests,
                                           std::span<const Completion> completions,
                                           std::span<const std::string> released,
                                           std::span<const MigrationCompletion> migrations,
                                           bool plan_watermark) {
    validate_requests(requests, released);
    BatchResult result;
    result.accepted.reserve(completions.size());
    result.migration_accepted.reserve(migrations.size());
    result.grants.reserve(requests.size());
    for (const auto& completion : completions) result.accepted.push_back(settle(completion));
    for (const auto& migration : migrations) result.migration_accepted.push_back(settle_migration(migration));
    for (const auto& id : released) release_request(id);
    for (const auto& request : requests) result.grants.push_back(acquire(request));
    if (plan_watermark) apply_watermark(result.migrations);
    return result;
}

// 命中长度由 PrefixManager 计算，命中页自动写入 RequestKV 并独立增加请求侧物理引用。
KVManager::Grant KVManager::acquire(const Request& request) {
    auto& local = requests_.try_emplace(request.request_id, empty_chain_, prefixes_.groups()).first->second;
    sync_pending_ready(local);
    local.chain.extend(request.token_ids);
    auto& grant = local.grant;
    if (grant.matched_tokens < local.chain.pages().size() * local.chain.page_size()) {
        if (auto match = prefixes_.match_and_pin(local.chain, grant.matched_tokens, request.allowed_pools);
            match.matched_tokens > 0) {
            if (observer_ && match.matched_tokens > grant.matched_tokens) {
                observer_->on_prefix_hit(match.matched_tokens - grant.matched_tokens);
            }
            grant.pin = std::make_shared<PrefixPin>(std::move(match.pin));
            grant.matched_tokens = match.matched_tokens;
            if (grant.matched_tokens > local.confirmed_tokens) {
                for (std::size_t i = 0; i < grant.pin->size(); ++i) {
                    apply_prefix_resource(local, (*grant.pin)[i]);
                }
                trim_request(local, grant.matched_tokens);
            }
        }
    }
    grant.pending.reset();  // 在途任务仍持有原租约，本轮不续期时归还管理器侧的旧租约。
    if (request.targets.empty()) return grant;
    grant.pending = claim(request, local);
    sync_pending_ready(local);
    return grant;
}

// 同一槽位的申请者共享同一个段，前置关系只在首次登记生产时确定。
std::shared_ptr<const PendingKV> KVManager::claim(const Request& request, const RequestKV& local) {
    auto lease = std::make_shared<PendingKV>();
    lease->producers_ = producers_;
    lease->prefix_ = local.grant.pin;
    lease->parts_.reserve(request.targets.size());
    for (const auto& target : request.targets) {
        const auto page_index = target.end / local.chain.page_size() - 1;
        const PrefixKey key{local.chain.pages()[page_index], target.group_id};
        auto ready = prefixes_.pin_ready(key);
        const bool produces = ready.size() == 0;
        if (produces) {
            if (auto it = producers_->by_key.find(key); it != producers_->by_key.end()) {
                lease->parts_.push_back({it->second, false});
                continue;
            }
        }

        auto segment = std::make_shared<PendingKV::Segment>(key, target.end, 0);
        if (page_index > 0) segment->parent = local.chain.pages()[page_index - 1];
        if (produces) {
            segment->production_id = next_production_id_++;
            std::lock_guard lock(producers_->mutex);
            for (auto index : target.after) {
                auto& input = lease->parts_[index].segment;
                segment->inputs.push_back(input);
                if (input->state == PendingKV::State::Pending) input->dependents.push_back(segment);
            }
            producers_->by_key.emplace(key, segment);
        } else {
            segment->state = PendingKV::State::Ready;
            segment->pin = std::move(ready);
        }
        lease->parts_.push_back({std::move(segment), produces});
    }
    return lease;
}

// 按原租约认领回包，即使请求已释放或同一页后来重新申请，结果也不会串到另一段。
bool KVManager::settle(const Completion& completion) {
    const auto& lease = completion.lease;
    const auto index = completion.segment;
    if (!lease || index >= lease->size() || !lease->produces(index)) return false;
    auto& segment = *lease->parts_[index].segment;
    if (segment.state != PendingKV::State::Pending || lease->producers_.lock() != producers_) return false;
    if (completion.pages.empty()) {
        PendingKV::finish(segment, producers_.get());
        return true;
    }
    if (!segment.inputs_ready()) return false;
    auto published =
        prefixes_.publish_and_pin(segment.key, {segment.key.group_id, segment.end, completion.pages}, segment.parent);
    if (published.accepted && has_pools()) acquire_physical_pages(completion.pages);
    PendingKV::finish(segment, producers_.get(), std::move(published.pin));
    return published.accepted;
}

// 结算在途本地迁址租约：Demote 校验独占 pin 原子迁址并释放旧池索引引用；
// Promote 机会式原地切回热 HBM（并发读时保留 DRAM 副本仅解锁本租约 pin）。
bool KVManager::settle_migration(const MigrationCompletion& completion) {
    const auto& lease = completion.lease;
    if (!lease || lease->state_ != MigrationLease::State::Pending ||
        lease->rollback_.lock() != migration_rollback_) {
        return false;
    }
    if (!completion.success) {
        lease->abort();
        return true;
    }
    if (lease->kind_ == MigrationLease::Kind::Promote) {
        if (auto old_dram = prefixes_.relocate(lease->src_pin_, lease->dst_pages_)) {
            if (has_pools()) {
                acquire_physical_pages(lease->dst_pages_);
                release_physical_pages(*old_dram);
            }
        } else {
            PrefixManager::unpin(lease->src_pin_);
        }
        lease->state_ = MigrationLease::State::Committed;
        lease->rollback_.reset();
        if (observer_ && !lease->dst_pages_.empty()) observer_->on_dram_promote(lease->dst_pages_.size());
        return true;
    }
    auto old_pages = prefixes_.relocate(lease->src_pin_, lease->dst_pages_);
    if (!old_pages) {
        // 拷贝中途被新请求命中变热（pins > 1）：拒绝迁址并自动退回预领目标页与自身 pin。
        lease->abort();
        return false;
    }
    // 目标页引用已正式转交给前缀索引；解除回滚钩子并立即归还旧池索引引用。
    lease->state_ = MigrationLease::State::Committed;
    lease->rollback_.reset();
    if (observer_ && !lease->dst_pages_.empty()) observer_->on_watermark_demote(lease->dst_pages_.size());
    if (has_pools()) release_physical_pages(*old_pages);
    return true;
}

// 执行 EvictionPolicy::plan_watermark() 产出的决策：先执行 DRAM Drop，再为冷 HBM 槽颁发 MigrationLease。
void KVManager::apply_watermark(std::vector<std::shared_ptr<const MigrationLease>>& out) {
    if (!has_pools()) return;
    const auto metas = allocator_.metas();
    const auto group_count = prefixes_.group_count();
    for (std::size_t g = 0; g < group_count; ++g) {
        const auto caps = allocator_.capacities();
        const auto decision = prefixes_.plan_watermark(g, caps, metas);
        if (decision.empty()) continue;

        for (const auto& drop : decision.drops) {
            if (auto evicted = prefixes_.evict_key({drop.key, g})) {
                if (observer_ && !evicted->pages.empty()) observer_->on_watermark_drop(evicted->pages.size());
                release_physical_pages(evicted->pages);
            }
        }

        for (const auto& demote : decision.demotions) {
            if (demote.dst_pools.empty()) continue;
            const PrefixKey key{demote.key, g};
            auto src_pin = prefixes_.pin_for_migration(key);
            if (src_pin.size() != 1) continue;

            std::vector<std::size_t> counts(allocator_.pool_count(), 0);
            bool valid_dst = true;
            for (const PoolId dst_pool : demote.dst_pools) {
                if (dst_pool >= counts.size()) {
                    valid_dst = false;
                    break;
                }
                ++counts[dst_pool];
            }
            if (!valid_dst) continue;

            const auto reservation = allocator_.try_reserve(counts);
            if (!reservation) continue;  // 目标池余量不足，src_pin 离开作用域自动归还。

            std::vector<PhysicalPage> dst_pages;
            dst_pages.reserve(demote.dst_pools.size());
            for (const PoolId dst_pool : demote.dst_pools) {
                const auto pages = allocator_.acquire(dst_pool, *reservation, 1);
                dst_pages.push_back({dst_pool, pages.front()});
            }
            std::vector<PhysicalPage> src_pages(src_pin[0].pages.begin(), src_pin[0].pages.end());
            out.push_back(std::shared_ptr<MigrationLease>(new MigrationLease(
                next_migration_id_++, MigrationLease::Kind::Demote, key, std::move(src_pin), std::move(src_pages),
                std::move(dst_pages), migration_rollback_)));
        }
    }
}

// 为请求备齐到 target_tokens 的全部槽位：合并 L2 DRAM 升迁与新增缺口做一次原子预留，领页写入块表并签发 Promote 租约。
bool KVManager::prepare(const std::string& request_id, std::size_t target_tokens,
                        std::span<const PoolId> target_pools,
                        std::vector<std::shared_ptr<const MigrationLease>>* promotions) {
    auto& req = requests_.at(request_id);
    sync_pending_ready(req);
    const auto group_count = req.groups.size();
    std::vector<std::size_t> missing(group_count, 0);
    std::size_t total_missing = 0;
    for (std::size_t g = 0; g < group_count; ++g) {
        missing[g] = req.groups[g].missing_slots(req.confirmed_tokens, target_tokens, req.page_size());
        total_missing += missing[g];
    }

    struct PromoteSlot {
        std::size_t group_id = 0;
        std::size_t page_idx = 0;
        bool is_restore_from = false;
    };
    auto has_host_dram = [this](std::span<const PhysicalPage> pages) {
        return std::ranges::any_of(pages, [this](const PhysicalPage& p) {
            return allocator_.tier(p.pool_id) == PoolTier::HostDRAM;
        });
    };
    auto for_each_slot = [&](auto&& fn) {
        for (std::size_t g = 0; g < group_count; ++g) {
            if (const auto rf = req.groups[g].restore_from(); !rf.empty()) {
                fn(g, req.groups[g].restore_end() / req.page_size() - 1, rf, true);
                continue;
            }
            const auto base = req.groups[g].slot_base();
            const auto end = base + req.groups[g].slot_count();
            for (std::size_t idx = base; idx < end; ++idx) {
                if (const auto sp = req.groups[g].slot(idx); !sp.empty()) fn(g, idx, sp, false);
            }
        }
    };

    std::vector<PromoteSlot> promote_slots;
    std::vector<std::size_t> promote_counts(group_count, 0);
    if (has_pools()) {
        for_each_slot([&](std::size_t g, std::size_t idx, std::span<const PhysicalPage> pages, bool is_rf) {
            if (has_host_dram(pages)) {
                promote_slots.push_back({g, idx, is_rf});
                ++promote_counts[g];
            }
        });
    }

    if (total_missing == 0 && promote_slots.empty()) return true;
    if (!has_pools()) throw std::logic_error("KVManager has no physical pools configured");
    if (!promote_slots.empty() && !promotions) {
        throw std::logic_error("KVManager::prepare encountered HostDRAM pages without promotions output");
    }

    std::vector<std::size_t> needed(group_count, 0);
    for (std::size_t g = 0; g < group_count; ++g) needed[g] = missing[g] + promote_counts[g];
    const auto per_group_pools = resolve_target_pools(target_pools, needed);

    std::vector<std::size_t> counts(allocator_.pool_count(), 0);
    for (std::size_t g = 0; g < group_count; ++g) {
        if (needed[g] == 0) continue;
        for (const PoolId pool : per_group_pools[g]) counts[pool] += needed[g];
    }

    const auto reservation = try_reserve(counts);
    if (!reservation) return false;

    if (!promote_slots.empty()) {
        const auto chain_pages = req.chain.pages();
        // 先为仍留在 HBM 的前缀槽独立保活 pin，并为待升迁 DRAM 槽各自取得 src_pin，再释放整体 grant.pin，
        // 保证无并发读时 Promote 租约可独占 relocate 回热 HBM，同时已命中的 HBM 槽不被误降级。
        if (req.grant.pin) {
            for_each_slot([&](std::size_t g, std::size_t idx, std::span<const PhysicalPage> pages, bool) {
                if (has_host_dram(pages) || idx >= chain_pages.size() || req.published_pins[g].contains(idx)) return;
                if (auto pin = prefixes_.pin_ready({chain_pages[idx], g}); pin.size() > 0) {
                    req.published_pins[g].emplace(idx, std::move(pin));
                }
            });
        }

        std::vector<PrefixPin> src_pins;
        src_pins.reserve(promote_slots.size());
        for (const auto& ps : promote_slots) {
            if (ps.page_idx >= chain_pages.size()) {
                throw std::out_of_range("Promote slot page_idx exceeds prefix hash chain length");
            }
            auto pin = prefixes_.pin_ready({chain_pages[ps.page_idx], ps.group_id});
            if (pin.size() != 1) throw std::logic_error("DRAM prefix slot disappeared before Promote");
            src_pins.push_back(std::move(pin));
        }
        req.grant.pin.reset();

        for (std::size_t i = 0; i < promote_slots.size(); ++i) {
            const auto& ps = promote_slots[i];
            const auto& pools = per_group_pools[ps.group_id];
            SlotPages dst_pages;
            dst_pages.reserve(pools.size());
            for (const PoolId pool : pools) {
                const auto pages = allocator_.acquire(pool, *reservation, 1);
                dst_pages.push_back({pool, pages.front()});
            }
            std::vector<PhysicalPage> dst_copy(dst_pages.begin(), dst_pages.end());
            SlotPages old_src = ps.is_restore_from
                                    ? req.groups[ps.group_id].replace_restore_from(std::move(dst_pages))
                                    : req.groups[ps.group_id].replace_slot(ps.page_idx, std::move(dst_pages));
            // 释放请求侧 DRAM 物理引用；源 DRAM 页继续由 Promote 租约的 src_pin 经 PrefixIndex 保活至 H2D 完成。
            release_physical_pages(old_src);
            const PrefixKey key{chain_pages[ps.page_idx], ps.group_id};
            promotions->push_back(std::shared_ptr<MigrationLease>(new MigrationLease(
                next_migration_id_++, MigrationLease::Kind::Promote, key, std::move(src_pins[i]),
                std::move(old_src), std::move(dst_copy), migration_rollback_)));
        }
    }

    for (std::size_t g = 0; g < group_count; ++g) {
        if (missing[g] == 0) continue;
        const auto& pools = per_group_pools[g];
        std::vector<SlotPages> allocated(missing[g]);
        for (auto& slot : allocated) slot.reserve(pools.size());
        for (const PoolId pool : pools) {
            const auto pages = allocator_.acquire(pool, *reservation, missing[g]);
            for (std::size_t i = 0; i < missing[g]; ++i) allocated[i].push_back({pool, pages[i]});
        }
        req.groups[g].fill_missing(req.confirmed_tokens, target_tokens, req.page_size(), allocated);
    }
    return true;
}

// 确认计算结果后，先将新写满且可原地发布的整页发布进前缀索引，再推进进度并裁剪过期槽位。
void KVManager::confirm(const std::string& request_id, std::span<const std::int32_t> confirmed_inputs) {
    auto& req = requests_.at(request_id);
    if (confirmed_inputs.size() < req.confirmed_tokens) {
        throw std::invalid_argument("confirmed_inputs cannot shrink below confirmed_tokens");
    }
    const auto page_size = req.page_size();
    const auto prev_pages = req.confirmed_tokens / page_size;
    const auto confirmed_pages = confirmed_inputs.size() / page_size;
    // 仅在 Decode 跨出已有链长度时增量计算新增整页哈希，避免每步从头重算。
    if (confirmed_pages > req.chain.pages().size()) req.chain.extend(confirmed_inputs);

    const auto groups = prefixes_.groups();
    for (std::size_t g = 0; g < groups.size(); ++g) {
        if (!groups[g].publishes_working_slot()) continue;
        for (std::size_t page_idx = prev_pages; page_idx < confirmed_pages; ++page_idx) {
            const auto pages = req.groups[g].slot(page_idx);
            if (pages.empty()) continue;
            const PrefixKey key{req.chain.pages()[page_idx], g};
            if (producers_->by_key.contains(key)) continue;
            const auto parent = page_idx > 0 ? std::optional<BlockHash>{req.chain.pages()[page_idx - 1]} : std::nullopt;
            SlotPages published_pages(pages.begin(), pages.end());
            auto published =
                prefixes_.publish_and_pin(key, {g, (page_idx + 1) * page_size, std::move(published_pages)}, parent);
            if (published.accepted) {
                if (has_pools()) acquire_physical_pages(pages);
                req.published_pins[g].emplace(page_idx, std::move(published.pin));
            }
        }
    }
    trim_request(req, confirmed_inputs.size());
}

const RequestKV* KVManager::find_request(const std::string& request_id) const {
    const auto it = requests_.find(request_id);
    return it == requests_.end() ? nullptr : &it->second;
}

}  // namespace laoyao::infer
