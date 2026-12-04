#include "kv_manager/kv_manager.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace laoyao::infer {

// 空链只计算一次根哈希，每个新请求从同一命名空间和页大小开始。
KVManager::KVManager(KVLayout layout)
    : empty_chain_(layout.page_size, layout.cache_namespace),
      allocator_(layout.pool_sizes),
      prefixes_(layout.page_size, std::move(layout.groups), std::move(layout.policy_factory)),
      pool_map_(detail::KVPoolMap::build(prefixes_.group_count(), layout.pool_sizes.size(),
                                         std::move(layout.group_pools))) {}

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

bool KVManager::can_evict_shortfalls(std::span<const std::size_t> counts) const {
    for (PoolId pool = 0; pool < counts.size(); ++pool) {
        const auto cap = allocator_.capacity(pool);
        if (counts[pool] <= cap.free - cap.reserved) continue;
        if (counts[pool] > cap.total - cap.reserved) return false;
        if (std::ranges::none_of(pool_map_.groups_of(pool),
                                 [this](std::size_t g) { return prefixes_.evictable_count(g) > 0; })) {
            return false;
        }
    }
    return true;
}

// 为指定物理池淘汰关联缓存组并归还索引物理引用，力争新腾出至少 target_pages 个空闲页。
std::size_t KVManager::evict(PoolId pool, std::size_t target_pages) {
    const auto groups = pool_map_.groups_of(pool);
    if (target_pages == 0) return 0;
    const auto initial_free = allocator_.capacity(pool).free;
    while (allocator_.capacity(pool).free - initial_free < target_pages) {
        bool progress = false;
        for (const auto group_id : groups) {
            auto evicted = prefixes_.evict(group_id, 1);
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
        const auto available = cap.free - cap.reserved;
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

// 输入只追加。预先检查可以让整批无效申请在接收任何物理页回报之前返回。
void KVManager::validate_requests(std::span<const Request> requests, std::span<const std::string> released) const {
    for (const auto& request : requests) {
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

// 同一轮刚发布的页可被新请求立即命中，已提交任务可以用原租约独立收尾。
KVManager::BatchResult KVManager::exchange(std::span<const Request> requests,
                                           std::span<const Completion> completions,
                                           std::span<const std::string> released) {
    validate_requests(requests, released);
    BatchResult result;
    result.accepted.reserve(completions.size());
    result.grants.reserve(requests.size());
    for (const auto& completion : completions) result.accepted.push_back(settle(completion));
    for (const auto& id : released) release_request(id);
    for (const auto& request : requests) result.grants.push_back(acquire(request));
    return result;
}

// 命中长度由 PrefixManager 计算，命中页自动写入 RequestKV 并独立增加请求侧物理引用。
KVManager::Grant KVManager::acquire(const Request& request) {
    auto& local = requests_.try_emplace(request.request_id, empty_chain_, prefixes_.groups()).first->second;
    sync_pending_ready(local);
    local.chain.extend(request.token_ids);
    auto& grant = local.grant;
    if (grant.matched_tokens < local.chain.pages().size() * local.chain.page_size()) {
        if (auto match = prefixes_.match_and_pin(local.chain, grant.matched_tokens); match.matched_tokens > 0) {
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

// 为请求备齐到 target_tokens 的全部槽位：自动同步已就绪段、跨池原子预留与领页写入块表。
bool KVManager::prepare(const std::string& request_id, std::size_t target_tokens) {
    auto& req = requests_.at(request_id);
    sync_pending_ready(req);
    const auto group_count = req.groups.size();
    std::vector<std::size_t> missing(group_count, 0);
    std::vector<std::size_t> counts(allocator_.pool_count(), 0);
    std::size_t total_missing = 0;
    for (std::size_t g = 0; g < group_count; ++g) {
        missing[g] = req.groups[g].missing_slots(req.confirmed_tokens, target_tokens, req.page_size());
        total_missing += missing[g];
        if (missing[g] == 0) continue;
        if (!has_pools()) throw std::logic_error("KVManager has no physical pools configured");
        for (const PoolId pool : pool_map_.pools_of(g)) counts[pool] += missing[g];
    }
    if (total_missing == 0) return true;

    const auto reservation = try_reserve(counts);
    if (!reservation) return false;

    for (std::size_t g = 0; g < group_count; ++g) {
        if (missing[g] == 0) continue;
        const auto pools = pool_map_.pools_of(g);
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
