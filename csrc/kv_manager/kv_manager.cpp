#include "kv_manager/kv_manager.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace laoyao::infer {

// 空链只计算一次根哈希，每个新请求从同一命名空间和页大小开始。
KVManager::KVManager(std::size_t page_size, std::string_view cache_namespace, std::vector<CacheGroup> groups,
                     EvictionPolicyFactory policy_factory, std::span<const std::size_t> pool_sizes)
    : empty_chain_(page_size, cache_namespace),
      allocator_(pool_sizes),
      prefixes_(page_size, std::move(groups), std::move(policy_factory)) {}

// 两种长度共用已发布页的读数。启用预测时，另计那些前置依赖仍可完成的生产。
std::optional<std::vector<kv::SearchResult>> KVManager::search(
    std::span<const Request> requests, bool include_potential) const {
    std::vector<kv::SearchResult> results;
    if (requests.empty()) return results;
    results.reserve(requests.size());
    std::optional<std::uint64_t> pending_version;
    PrefixManager::PendingLookup pending;
    if (include_potential) {
        const auto lock = producers_->try_read(pending_version);
        if (!lock) return std::nullopt;
        if (!producers_->by_key.empty()) {
            pending = [&](const PrefixKey& key) { return producers_->try_contains(key, pending_version); };
        }
    }

    std::optional<std::uint64_t> published_version;
    for (const auto& request : requests) {
        auto chain = empty_chain_;
        chain.extend(request.token_ids);
        auto& result = results.emplace_back();
        if (!prefixes_.try_search(chain, pending, published_version, result)) return std::nullopt;
        if (include_potential && !pending) result.potential_tokens = static_cast<std::int64_t>(result.ready_tokens);
    }
    // 生产记录从采样到扫描已发布页期间必须属于同一版本。
    if (pending_version && !producers_->try_read(pending_version)) return std::nullopt;
    return results;
}

// 输入只追加。预先检查可以让整批无效申请在接收任何物理页回报之前返回。
void KVManager::validate_requests(std::span<const Request> requests, std::span<const std::string> released) const {
    if (requests.empty()) return;
    std::unordered_map<std::string_view, std::size_t> page_counts;
    for (const auto& id : released) page_counts.emplace(id, 0);
    for (const auto& request : requests) {
        auto [count, first] = page_counts.try_emplace(request.request_id, 0);
        if (first) {
            auto local = requests_.find(request.request_id);
            if (local != requests_.end()) count->second = local->second.chain.pages().size();
        }
        const auto pages = request.token_ids.size() / empty_chain_.page_size();
        if (pages < count->second) throw std::invalid_argument("a prefix hash chain cannot shrink");
        count->second = pages;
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
    for (const auto& id : released) requests_.erase(id);
    for (const auto& request : requests) result.grants.push_back(acquire(request));
    return result;
}

// 命中长度由 PrefixManager 计算，新 pin 与 Scheduler 和在途任务共享。
KVManager::Grant KVManager::acquire(const Request& request) {
    auto& local = requests_.try_emplace(request.request_id, empty_chain_).first->second;
    local.chain.extend(request.token_ids);
    auto& grant = local.grant;
    if (grant.matched_tokens < local.chain.pages().size() * local.chain.page_size()) {
        auto match = prefixes_.match_and_pin(local.chain);
        if (match.matched_tokens > grant.matched_tokens) {
            grant.pin = std::make_shared<PrefixPin>(std::move(match.pin));
            grant.matched_tokens = match.matched_tokens;
        }
    }
    grant.pending.reset();  // 在途任务仍持有原租约，本轮不续期时归还管理器侧的旧租约。
    if (request.targets.empty()) return grant;
    grant.pending = claim(request, local);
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
            ++producers_->revision;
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
    PendingKV::finish(segment, producers_.get(), std::move(published.pin));
    return published.accepted;
}

// 直接发布时按实际输入重建目标哈希，保留已登记生产者的独占发布权。
bool KVManager::publish_ready(const std::string& request_id, std::span<const std::int32_t> confirmed_inputs,
                              PrefixResource resource) {
    const auto it = requests_.find(request_id);
    if (it == requests_.end() || resource.pages.empty() || resource.end > confirmed_inputs.size() ||
        !prefixes_.can_publish(resource.end, resource.group_id)) return false;

    auto confirmed_chain = empty_chain_;
    confirmed_chain.extend(confirmed_inputs.first(resource.end));
    const auto confirmed = confirmed_chain.pages();
    const auto known = it->second.chain.pages();
    const auto overlap = std::min(confirmed.size(), known.size());
    if (overlap && confirmed[overlap - 1] != known[overlap - 1]) return false;
    if (producers_->by_key.contains({confirmed.back(), resource.group_id})) return false;
    return prefixes_.publish(confirmed_chain, std::move(resource));
}

}  // namespace laoyao::infer
