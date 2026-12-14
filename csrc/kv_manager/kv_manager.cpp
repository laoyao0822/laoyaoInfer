#include "kv_manager/kv_manager.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace laoyao::infer {

// 空链只计算一次根哈希，每个新请求从同一命名空间和页大小开始；仅在配置了 HostDRAM 池时实例化 TieredMigrator。
KVManager::KVManager(KVLayout layout, KVObserver* observer)
    : cache_namespace_(std::move(layout.cache_namespace)),
      empty_chain_(layout.page_size, cache_namespace_),
      allocator_(layout.pool_sizes, layout.pool_metas),
      prefixes_(layout.page_size, std::move(layout.groups), std::move(layout.policy_factory)),
      pool_map_(detail::KVPoolMap::build(prefixes_.group_count(), layout.pool_sizes.size(),
                                         std::move(layout.group_pools), allocator_.metas(),
                                         std::move(layout.group_striped))),
      reserver_(allocator_, prefixes_, pool_map_),
      observer_(observer),
      page_rollback_(std::make_shared<detail::PageRollbackBridge>(
          detail::PageRollbackBridge{[this](std::span<const PhysicalPage> pages) { reserver_.release_pages(pages); }})) {
    if (std::ranges::any_of(allocator_.metas(), [](const PoolMeta& m) { return m.tier == PoolTier::HostDRAM; })) {
        migrator_.emplace(allocator_, prefixes_, reserver_, page_rollback_, observer_);
    }
}

std::vector<PoolCapacity> KVManager::capacities(bool include_reclaimable) const {
    auto caps = allocator_.capacities();
    if (!include_reclaimable) return caps;
    for (PoolId p = 0; p < caps.size(); ++p) {
        std::size_t reclaimable = 0;
        for (const auto g : pool_map_.groups_of(p)) reclaimable += prefixes_.unpinned_count(g, p);
        caps[p].free = std::min(caps[p].total, caps[p].free + reclaimable);
    }
    return caps;
}

std::vector<std::vector<PoolId>> KVManager::striped_pool_groups() const {
    std::vector<std::vector<PoolId>> out;
    if (pool_map_.empty()) return out;
    for (std::size_t g = 0; g < prefixes_.group_count(); ++g) {
        if (!pool_map_.is_striped(g)) continue;
        const auto pools = pool_map_.alloc_pools_of(g);
        if (pools.size() > 1) out.emplace_back(pools.begin(), pools.end());
    }
    return out;
}

std::size_t KVManager::prefill_match_limit(std::size_t prompt_size) const {
    if (prompt_size == 0) return 0;
    const auto page_size = empty_chain_.page_size();
    bool all_inplace = true;
    std::size_t step = page_size;
    for (const auto& g : prefixes_.groups()) {
        if (!g.publishes_working_slot()) all_inplace = false;
        const auto interval = g.publish_interval(page_size);
        if (interval == 0) return 0;
        step = std::lcm(step, interval);
    }
    const auto limit = all_inplace ? prompt_size : prompt_size - 1;
    return (limit / step) * step;
}

std::vector<BlockHash> KVManager::block_hashes(std::span<const std::int32_t> token_ids,
                                               std::span<const MultimodalSpan> mm_spans) const {
    auto chain = empty_chain_;
    chain.extend(token_ids, mm_spans);
    const auto pages = chain.pages();
    return {pages.begin(), pages.end()};
}

void KVManager::apply_prefix_resource(RequestKV& req, const PrefixResource& resource) {
    if (resource.group_id >= req.groups.size()) return;
    const auto result = req.groups[resource.group_id].apply_prefix(resource.end, resource.pages, req.page_size());
    if (result.retained) reserver_.acquire_pages(resource.pages);
    if (!result.replaced.empty()) reserver_.release_pages(result.replaced);
    if (result.retained || !result.replaced.empty()) ++req.version;
}

namespace {

bool all_pools_allowed(std::span<const PoolId> pools, std::span<const PoolId> allowed_pools) {
    return allowed_pools.empty() ||
           (!pools.empty() && std::ranges::all_of(pools, [allowed_pools](PoolId p) {
                return std::ranges::find(allowed_pools, p) != allowed_pools.end();
            }));
}

bool all_pages_allowed(std::span<const PhysicalPage> pages, std::span<const PoolId> allowed_pools) {
    return allowed_pools.empty() ||
           (!pages.empty() && std::ranges::all_of(pages, [allowed_pools](const PhysicalPage& p) {
                return std::ranges::find(allowed_pools, p.pool_id) != allowed_pools.end();
            }));
}

}  // namespace

void KVManager::sync_pending_ready(RequestKV& req) {
    const auto& pending = req.grant.pending;
    if (!pending) return;
    bool all_ready = true;
    std::vector<std::size_t> group_max_end(req.groups.size(), std::max(req.confirmed_tokens, req.grant.matched_tokens));
    for (std::size_t i = 0; i < pending->size(); ++i) {
        const auto& segment = (*pending)[i];
        if (segment.state != PendingKV::State::Ready) {
            all_ready = false;
            continue;
        }
        if (pending->publishes(i)) {
            if (const auto* res = segment.ready_resource()) {
                apply_prefix_resource(req, *res);
                if (res->group_id < group_max_end.size()) {
                    group_max_end[res->group_id] = std::max(group_max_end[res->group_id], res->end);
                }
            }
        } else if (segment.key.group_id < group_max_end.size()) {
            group_max_end[segment.key.group_id] = std::max(group_max_end[segment.key.group_id], segment.end);
        }
    }
    if (all_ready && !group_max_end.empty()) {
        const auto common_end = *std::ranges::min_element(group_max_end);
        if (common_end > req.confirmed_tokens) trim_request(req, common_end);
    }
}

void KVManager::trim_request(RequestKV& req, std::size_t confirmed_tokens) {
    if (confirmed_tokens > req.confirmed_tokens) req.confirmed_tokens = confirmed_tokens;
    bool changed = false;
    for (std::size_t g = 0; g < req.groups.size(); ++g) {
        const auto prev_base = req.groups[g].slot_base();
        const auto freed = req.groups[g].trim(req.confirmed_tokens, req.page_size());
        if (!freed.empty()) {
            reserver_.release_pages(freed);
            changed = true;
        }
        if (req.groups[g].slot_base() != prev_base) changed = true;
        if (req.groups[g].restore_from().empty()) req.transient_pins[g] = PrefixPin{};
        const auto base = req.groups[g].slot_base();
        std::erase_if(req.published_pins[g], [base](const auto& item) { return item.first < base; });
    }
    if (changed) ++req.version;
}

void KVManager::release_request(const std::string& request_id) {
    const auto it = requests_.find(request_id);
    if (it == requests_.end()) return;
    reserver_.release_pages(it->second.take_all_pages());
    requests_.erase(it);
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
        chain.extend(request.token_ids, request.mm_spans);
        auto result = prefixes_.search(chain, pending);
        if (include_potential && !pending) result.potential_tokens = static_cast<std::int64_t>(result.ready_tokens);
        results.push_back(result);
    }
    return results;
}

std::vector<std::size_t> KVManager::prefix_hits_by_pools(std::span<const std::int32_t> token_ids,
                                                         std::span<const std::span<const PoolId>> pool_sets,
                                                         bool for_prefill,
                                                         std::span<const MultimodalSpan> mm_spans) const {
    for (const auto pools : pool_sets) {
        for (const PoolId p : pools) {
            if (p >= allocator_.pool_count()) throw std::out_of_range("pool_id out of range in prefix_hits_by_pools");
        }
    }
    if (pool_sets.empty()) return {};
    if (for_prefill) token_ids = token_ids.first(prefill_match_limit(token_ids.size()));
    if (token_ids.size() < empty_chain_.page_size()) return std::vector<std::size_t>(pool_sets.size(), 0);
    auto chain = empty_chain_;
    chain.extend(token_ids, mm_spans);
    return prefixes_.match_tokens_by_pools(chain, pool_sets);
}

// 输入只追加。预先检查可以让整批无效申请在接收任何物理页回报之前返回。
void KVManager::validate_requests(std::span<const Request> requests, std::span<const std::string> released) const {
    for (const auto& request : requests) {
        for (const PoolId p : request.allowed_pools) {
            if (p >= allocator_.pool_count()) throw std::out_of_range("allowed_pool out of range");
        }
        if (!request.page_hashes.empty()) {
            if (!request.request_id.empty() || !request.token_ids.empty() || !request.targets.empty() ||
                request.allocate_targets || !request.target_pools.empty() || !request.mm_spans.empty()) {
                throw std::invalid_argument("stateless page_hashes pin request must not set request_id/tokens/targets");
            }
            continue;
        }
        if (request.request_id.empty()) {
            if (request.token_ids.empty() || request.targets.empty()) {
                throw std::invalid_argument(
                    "stateless KVManager::Request requires page_hashes or non-empty token_ids with publish targets");
            }
            for (const auto& target : request.targets) {
                if (!target.publish) {
                    throw std::invalid_argument("stateless target claim only supports publish=true targets");
                }
            }
        }
        for (const PoolId p : request.target_pools) {
            if (p >= allocator_.pool_count()) throw std::out_of_range("target_pool out of range");
        }
        if (!request.request_id.empty() && std::ranges::find(released, request.request_id) == released.end()) {
            if (auto local = requests_.find(request.request_id); local != requests_.end()) {
                if (request.token_ids.size() / empty_chain_.page_size() < local->second.chain.pages().size()) {
                    throw std::invalid_argument("a prefix hash chain cannot shrink");
                }
            }
        }
        for (std::size_t i = 0; i < request.targets.size(); ++i) {
            const auto& target = request.targets[i];
            if (target.publish) {
                if (target.end > request.token_ids.size() || !prefixes_.can_publish(target.end, target.group_id)) {
                    throw std::invalid_argument("invalid KV target boundary");
                }
            } else {
                if (target.end == 0 || target.end > request.token_ids.size() ||
                    target.group_id >= prefixes_.group_count()) {
                    throw std::invalid_argument("invalid exclusive KV target boundary");
                }
            }
            if (std::ranges::any_of(target.after, [i](auto index) { return index >= i; })) {
                throw std::invalid_argument("KV inputs must precede their target");
            }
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
    for (const auto& migration : migrations) {
        result.migration_accepted.push_back(migrator_ ? migrator_->settle(migration) : false);
    }
    for (const auto& id : released) release_request(id);
    for (const auto& request : requests) result.grants.push_back(acquire(request));
    if (plan_watermark && migrator_) migrator_->apply_watermark(result.migrations);
    return result;
}

// 命中长度由 PrefixManager 计算，命中页自动写入 RequestKV 并独立增加请求侧物理引用。
RequestKV& KVManager::acquire_local(const std::string& request_id, std::span<const std::int32_t> token_ids,
                                    std::span<const PoolId> allowed_pools, std::size_t max_match_tokens,
                                    std::span<const MultimodalSpan> mm_spans) {
    auto& local = requests_.try_emplace(request_id, empty_chain_, prefixes_.groups()).first->second;
    sync_pending_ready(local);
    local.chain.extend(token_ids, mm_spans);
    auto& grant = local.grant;
    const auto max_pages = std::min(local.chain.pages().size(), max_match_tokens / local.chain.page_size());
    if (grant.matched_tokens < max_pages * local.chain.page_size()) {
        if (auto match = prefixes_.match_and_pin(local.chain.pages().first(max_pages), grant.matched_tokens,
                                                 allowed_pools);
            match.matched_tokens > 0) {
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
    return local;
}

KVManager::Grant KVManager::acquire(const Request& request) {
    if (!request.page_hashes.empty()) {
        auto match = prefixes_.match_and_pin(request.page_hashes, request.min_match_tokens, request.allowed_pools);
        if (match.matched_tokens == 0) return {};
        return Grant{.matched_tokens = match.matched_tokens,
                     .pin = std::make_shared<PrefixPin>(std::move(match.pin))};
    }
    if (request.request_id.empty()) {
        // 无状态前缀回填（P->P / D->P PrefixPull）：不创建 RequestKV、不重复计前缀命中，仅做 PendingKV 去重与预留。
        auto chain = empty_chain_;
        chain.extend(request.token_ids, request.mm_spans);
        return Grant{.pending = claim(request, chain, {})};
    }

    const auto prev_it = requests_.find(request.request_id);
    const auto prev_matched = prev_it == requests_.end() ? std::size_t{0} : prev_it->second.grant.matched_tokens;
    auto& local = acquire_local(request.request_id, request.token_ids, request.allowed_pools, request.token_ids.size(),
                                request.mm_spans);
    if (observer_ && local.grant.matched_tokens > prev_matched) {
        observer_->on_prefix_hit(local.grant.matched_tokens - prev_matched);
    }
    local.grant.pending.reset();  // 在途任务仍持有原租约，本轮不续期时归还管理器侧的旧租约。
    if (request.targets.empty()) return local.grant;
    local.grant.pending = claim(request, local.chain, local.grant.pin);
    sync_pending_ready(local);
    return local.grant;
}

// 同一槽位的申请者共享同一个段，前置关系只在首次登记生产时确定；开启 allocate_targets 时先完成原子预留再登记，OOM 零副作用。
std::shared_ptr<const PendingKV> KVManager::claim(const Request& request, const BlockHashChain& chain,
                                                  std::shared_ptr<const PrefixPin> prefix_pin) {
    struct PlannedTarget {
        PrefixKey key{};
        std::size_t page_index = 0;
        bool publish = true;
        bool produces = false;
        PrefixPin ready;
        std::shared_ptr<PendingKV::Segment> existing;
    };

    const auto group_count = prefixes_.group_count();
    std::vector<PlannedTarget> planned;
    planned.reserve(request.targets.size());
    std::vector<std::size_t> slot_counts(group_count, 0);
    std::map<PrefixKey, std::size_t> new_by_key;

    for (std::size_t i = 0; i < request.targets.size(); ++i) {
        const auto& target = request.targets[i];
        PlannedTarget item;
        item.publish = target.publish;
        if (!target.publish) {
            item.page_index =
                prefixes_.groups()[target.group_id].publishes_working_slot() ? (target.end - 1) / chain.page_size()
                                                                             : std::size_t{0};
            item.key = {BlockHash{}, target.group_id};
            item.produces = true;
            ++slot_counts[target.group_id];
            planned.push_back(std::move(item));
            continue;
        }
        item.page_index = target.end / chain.page_size() - 1;
        item.key = PrefixKey{chain.pages()[item.page_index], target.group_id};
        item.ready = prefixes_.pin_ready(item.key, request.allowed_pools);
        if (item.ready.size() == 0) {
            if (auto it = producers_->by_key.find(item.key); it != producers_->by_key.end()) {
                for (const auto& candidate : it->second) {
                    if (all_pools_allowed(candidate->pools, request.allowed_pools)) {
                        item.existing = candidate;
                        break;
                    }
                }
            }
            if (!item.existing && !new_by_key.contains(item.key)) {
                item.produces = true;
                new_by_key.emplace(item.key, i);
                ++slot_counts[target.group_id];
            }
        }
        planned.push_back(std::move(item));
    }

    std::vector<std::vector<PoolId>> per_group_pools;
    std::optional<ReservationId> reservation;
    if (request.allocate_targets) {
        const bool any_needed = std::ranges::any_of(slot_counts, [](std::size_t n) { return n > 0; });
        if (any_needed) {
            if (!reserver_.has_pools()) throw std::logic_error("KVManager has no physical pools configured");
            per_group_pools = reserver_.resolve_target_pools(request.target_pools, slot_counts);
            std::vector<std::size_t> counts(allocator_.pool_count(), 0);
            for (std::size_t i = 0; i < request.targets.size(); ++i) {
                if (!planned[i].produces) continue;
                const auto g = request.targets[i].group_id;
                for (const PoolId pool : reserver_.slot_pools(g, per_group_pools[g], planned[i].page_index)) {
                    ++counts[pool];
                }
            }
            reservation = reserver_.try_reserve(counts);
            if (!reservation) return nullptr;
        }
    }

    auto lease = std::make_shared<PendingKV>();
    lease->request_id_ = request.request_id;
    lease->producers_ = producers_;
    lease->rollback_ = page_rollback_;
    lease->prefix_ = std::move(prefix_pin);
    lease->parts_.reserve(request.targets.size());

    for (std::size_t i = 0; i < request.targets.size(); ++i) {
        const auto& target = request.targets[i];
        auto& item = planned[i];

        if (item.existing) {
            lease->parts_.push_back({std::move(item.existing), false, true, {}});
            continue;
        }
        if (item.publish && !item.produces && item.ready.size() == 0) {
            // 同批次重复 key 共享首次登记的新段。
            const auto first_idx = new_by_key.at(item.key);
            lease->parts_.push_back({lease->parts_[first_idx].segment, false, true, {}});
            continue;
        }

        auto segment = std::make_shared<PendingKV::Segment>(item.key, target.end, 0);
        if (item.publish && item.page_index > 0) segment->parent = chain.pages()[item.page_index - 1];
        std::vector<PhysicalPage> allocated;
        if (item.produces) {
            if (reservation) {
                allocated = reserver_.acquire_slot(
                    reserver_.slot_pools(target.group_id, per_group_pools[target.group_id], item.page_index),
                    *reservation);
                segment->pools.reserve(allocated.size());
                for (const auto& p : allocated) segment->pools.push_back(p.pool_id);
            }
            segment->allowed_pools.assign(request.allowed_pools.begin(), request.allowed_pools.end());
            segment->production_id = next_production_id_++;
            std::lock_guard lock(producers_->mutex);
            for (auto index : target.after) {
                auto& input = lease->parts_[index].segment;
                segment->inputs.push_back(input);
                if (input->state == PendingKV::State::Pending) input->dependents.push_back(segment);
            }
            if (item.publish) producers_->by_key[item.key].push_back(segment);
        } else {
            segment->state = PendingKV::State::Ready;
            segment->pin = std::move(item.ready);
        }
        lease->parts_.push_back({std::move(segment), item.produces, item.publish, std::move(allocated)});
    }
    return lease;
}

// 按原租约认领回包，即使请求已释放或同一页后来重新申请，结果也不会串到另一段。
bool KVManager::settle(const Completion& completion) {
    const auto& lease = completion.lease;
    const auto index = completion.segment;
    if (!lease || index >= lease->size() || !lease->produces(index)) return false;
    const auto& part = lease->parts_[index];
    auto& segment = *part.segment;
    if (segment.state != PendingKV::State::Pending || lease->producers_.lock() != producers_) return false;

    const std::span<const PhysicalPage> pages =
        completion.use_allocated_pages ? std::span<const PhysicalPage>(part.allocated_pages)
                                       : std::span<const PhysicalPage>(completion.pages);
    if (pages.empty()) {
        PendingKV::finish(segment, part.publish ? producers_.get() : nullptr);
        return true;
    }
    if (!segment.inputs_ready()) return false;

    if (!part.publish) {
        const auto req_it = requests_.find(lease->request_id_);
        if (req_it == requests_.end()) {
            PendingKV::finish(segment, nullptr);
            return false;
        }
        auto& req = req_it->second;
        const auto g = segment.key.group_id;
        const auto logical_idx =
            prefixes_.groups()[g].publishes_working_slot() ? (segment.end - 1) / req.page_size() : std::size_t{0};
        auto replaced = req.groups[g].install_slot(logical_idx, SlotPages(pages.begin(), pages.end()));
        ++req.version;
        reserver_.acquire_pages(pages);
        if (!replaced.empty()) reserver_.release_pages(replaced);
        segment.state = PendingKV::State::Ready;
        segment.inputs.clear();
        segment.dependents.clear();
        sync_pending_ready(req);
        trim_request(req, segment.end);
        return true;
    }

    auto published = prefixes_.publish_and_pin(
        segment.key, {segment.key.group_id, segment.end, SlotPages(pages.begin(), pages.end())}, segment.parent);
    if (published.accepted) {
        reserver_.acquire_pages(pages);
        PendingKV::finish(segment, producers_.get(), std::move(published.pin));
        return true;
    }
    if (published.pin.size() > 0 && all_pages_allowed(published.pin[0].pages, segment.allowed_pools)) {
        PendingKV::finish(segment, producers_.get(), std::move(published.pin));
        return false;
    }
    // 全局前缀表已由其他不兼容池域（如多 DP 另一域）占用：保留本域自产物理页，经段内 RAII 交付给本域请求与搭便车方。
    reserver_.acquire_pages(pages);
    PendingKV::finish(segment, producers_.get(), {},
                      PrefixResource{segment.key.group_id, segment.end, SlotPages(pages.begin(), pages.end())},
                      page_rollback_);
    return false;
}

// 为单条请求备齐到 target_tokens 的全部必选槽位：按需合并 L2 升迁与新增缺口做一次原子预留并写入块表。
bool KVManager::prepare_mandatory(RequestKV& req, std::size_t target_tokens, std::span<const PoolId> target_pools,
                                  std::vector<std::shared_ptr<const MigrationLease>>* promotions) {
    sync_pending_ready(req);
    const auto group_count = req.groups.size();
    std::vector<std::vector<std::size_t>> missing_indices(group_count);
    std::size_t total_missing = 0;
    for (std::size_t g = 0; g < group_count; ++g) {
        missing_indices[g] = req.groups[g].missing_slot_indices(req.confirmed_tokens, target_tokens, req.page_size());
        total_missing += missing_indices[g].size();
    }

    std::vector<std::size_t> promote_counts(group_count, 0);
    auto promote_slots =
        migrator_ ? migrator_->collect_promotions(req, promote_counts) : std::vector<TieredMigrator::PromoteSlot>{};

    if (total_missing == 0 && promote_slots.empty()) return true;
    if (!reserver_.has_pools()) throw std::logic_error("KVManager has no physical pools configured");
    if (!promote_slots.empty() && !promotions) {
        throw std::logic_error("KVManager::prepare encountered HostDRAM pages without promotions output");
    }

    std::vector<std::size_t> needed(group_count, 0);
    for (std::size_t g = 0; g < group_count; ++g) needed[g] = missing_indices[g].size() + promote_counts[g];
    const auto per_group_pools = reserver_.resolve_target_pools(target_pools, needed);

    std::vector<std::size_t> counts(allocator_.pool_count(), 0);
    for (std::size_t g = 0; g < group_count; ++g) {
        if (missing_indices[g].empty()) continue;
        if (!reserver_.is_striped(g)) {
            for (const PoolId pool : per_group_pools[g]) counts[pool] += missing_indices[g].size();
        } else {
            for (const std::size_t idx : missing_indices[g]) {
                for (const PoolId pool : reserver_.slot_pools(g, per_group_pools[g], idx)) ++counts[pool];
            }
        }
    }
    for (const auto& ps : promote_slots) {
        for (const PoolId pool : reserver_.slot_pools(ps.group_id, per_group_pools[ps.group_id], ps.page_idx)) {
            ++counts[pool];
        }
    }

    const auto reservation = reserver_.try_reserve(counts);
    if (!reservation) return false;

    if (!promote_slots.empty()) {
        migrator_->commit_promotions(req, promote_slots, *reservation, per_group_pools, *promotions);
        ++req.version;
    }
    for (std::size_t g = 0; g < group_count; ++g) {
        if (missing_indices[g].empty()) continue;
        std::vector<SlotPages> allocated;
        if (!reserver_.is_striped(g)) {
            allocated = reserver_.acquire_slots(per_group_pools[g], *reservation, missing_indices[g].size());
        } else {
            allocated.reserve(missing_indices[g].size());
            for (const std::size_t idx : missing_indices[g]) {
                allocated.push_back(
                    reserver_.acquire_slot(reserver_.slot_pools(g, per_group_pools[g], idx), *reservation));
            }
        }
        req.groups[g].fill_missing(req.confirmed_tokens, target_tokens, req.page_size(), allocated);
    }
    if (total_missing > 0) ++req.version;
    return true;
}

// 调度主路径的统一准入与备槽入口：先按 FCFS 完成整批必选准入，再对已放行项执行组件可选扩展。
KVManager::PrepareResult KVManager::prepare(
    std::span<const StepRequest> items, std::span<const PoolId> target_pools,
    std::vector<std::shared_ptr<const MigrationLease>>* promotions) {
    PrepareResult result;
    result.matched_tokens.reserve(items.size());
    std::vector<RequestKV*> admitted_reqs;
    admitted_reqs.reserve(items.size());

    for (const auto& item : items) {
        const bool is_new_waiting = !item.prompt_tokens.empty() && !requests_.contains(item.request_id);
        RequestKV* req = nullptr;
        std::size_t prev_matched = 0;
        if (!item.prompt_tokens.empty()) {
            for (const PoolId p : item.allowed_pools) {
                if (p >= allocator_.pool_count()) throw std::out_of_range("allowed_pool out of range");
            }
            if (!is_new_waiting) prev_matched = requests_.at(item.request_id).grant.matched_tokens;
            const auto max_match =
                item.is_prefill ? prefill_match_limit(item.prompt_tokens.size()) : item.prompt_tokens.size();
            req = &acquire_local(item.request_id, item.prompt_tokens, item.allowed_pools, max_match, item.mm_spans);
        } else {
            req = &requests_.at(item.request_id);
        }
        if (!prepare_mandatory(*req, item.end, target_pools, promotions)) {
            if (is_new_waiting) release_request(item.request_id);
            break;
        }
        if (!item.prompt_tokens.empty() && observer_ && req->grant.matched_tokens > prev_matched) {
            observer_->on_prefix_hit(req->grant.matched_tokens - prev_matched);
        }
        result.matched_tokens.push_back(std::max(req->grant.matched_tokens, req->confirmed_tokens));
        admitted_reqs.push_back(req);
    }
    result.admitted = result.matched_tokens.size();

    if (!reserver_.has_pools() || result.admitted == 0) return result;
    const auto group_count = prefixes_.group_count();
    std::vector<std::vector<PoolId>> all_group_pools;
    std::vector<std::size_t> counts;

    for (std::size_t i = 0; i < result.admitted; ++i) {
        const auto& item = items[i];
        auto& req = *admitted_reqs[i];
        const auto page_size = req.page_size();
        const auto begin = item.prompt_tokens.empty() ? item.begin : std::min(item.begin, result.matched_tokens[i]);
        for (std::size_t g = 0; g < group_count; ++g) {
            const auto plan = req.groups[g].plan_step_extra(begin, item.end, page_size, item.is_prefill);
            if (plan.kind == StepExtraPlan::Kind::None) continue;
            if (plan.snapshot_end > 0 && plan.snapshot_end % page_size == 0) {
                const auto page_idx = plan.snapshot_end / page_size - 1;
                if (page_idx < req.chain.pages().size()) {
                    const PrefixKey key{req.chain.pages()[page_idx], g};
                    if (prefixes_.contains(key) || producers_->by_key.contains(key)) continue;
                }
            }
            if (all_group_pools.empty()) {
                all_group_pools =
                    reserver_.resolve_target_pools(target_pools, std::vector<std::size_t>(group_count, 1));
                counts.resize(allocator_.pool_count(), 0);
            }
            std::ranges::fill(counts, 0);
            for (const PoolId pool : all_group_pools[g]) counts[pool] += 1;
            const auto reservation = reserver_.try_reserve(counts);
            if (!reservation) continue;
            req.groups[g].commit_step_extra(begin, item.end, plan,
                                            reserver_.acquire_slot(all_group_pools[g], *reservation));
            ++req.version;
        }
    }
    return result;
}

// 确认计算结果后，统一提取各组件已确认可发布的整页/快照进前缀索引，再推进进度并裁剪过期槽位。
void KVManager::confirm(const std::string& request_id, std::span<const std::int32_t> confirmed_inputs,
                        bool is_terminal) {
    auto& req = requests_.at(request_id);
    if (confirmed_inputs.size() < req.confirmed_tokens) {
        throw std::invalid_argument("confirmed_inputs cannot shrink below confirmed_tokens");
    }
    const auto page_size = req.page_size();
    const auto prev_confirmed = req.confirmed_tokens;
    // 仅在 Decode 跨出已有链长度时增量计算新增整页哈希，避免每步从头重算。
    if (confirmed_inputs.size() / page_size > req.chain.pages().size()) req.chain.extend(confirmed_inputs);

    bool snapshots_changed = false;
    for (std::size_t g = 0; g < req.groups.size(); ++g) {
        auto snaps =
            req.groups[g].take_confirmed_snapshots(prev_confirmed, confirmed_inputs.size(), page_size, is_terminal);
        if (!snaps.empty()) snapshots_changed = true;
        for (auto& snap : snaps) {
            const auto page_idx = snap.end / page_size - 1;
            const PrefixKey key{req.chain.pages()[page_idx], g};
            if (producers_->by_key.contains(key)) {
                if (snap.owns_pages) reserver_.release_pages(snap.pages);
                continue;
            }
            const auto parent = page_idx > 0 ? std::optional<BlockHash>{req.chain.pages()[page_idx - 1]} : std::nullopt;
            bool accepted = false;
            if (snap.owns_pages) {
                accepted = prefixes_.publish(req.chain, {g, snap.end, snap.pages});
                if (!accepted) reserver_.release_pages(snap.pages);
            } else if (auto published = prefixes_.publish_and_pin(key, {g, snap.end, snap.pages}, parent);
                       published.accepted) {
                accepted = true;
                reserver_.acquire_pages(snap.pages);
                if (!req.groups[g].restore_from().empty()) req.transient_pins[g] = std::move(published.pin);
                else req.published_pins[g].emplace(page_idx, std::move(published.pin));
            }
            if (accepted && snap.replace_previous) {
                if (auto& prev = req.replaced_snapshot_keys[g]; prev && *prev != key) {
                    if (auto evicted = prefixes_.evict_key(*prev)) reserver_.release_pages(evicted->pages);
                }
                req.replaced_snapshot_keys[g] = key;
            }
        }
    }
    if (snapshots_changed) ++req.version;
    trim_request(req, confirmed_inputs.size());
}

const RequestKV* KVManager::find_request(const std::string& request_id) const {
    const auto it = requests_.find(request_id);
    return it == requests_.end() ? nullptr : &it->second;
}

}  // namespace laoyao::infer
