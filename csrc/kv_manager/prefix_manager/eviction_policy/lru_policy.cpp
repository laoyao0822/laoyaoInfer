#include "kv_manager/prefix_manager/eviction_policy/eviction_policy.h"

#include <cstdint>
#include <set>
#include <unordered_map>
#include <utility>

namespace laoyao::infer {
namespace {

// LRU 策略在内部自行维护逻辑时钟和可淘汰集合，按上次使用时间从早到晚淘汰。
class LruEvictionPolicy final : public EvictionPolicy {
public:
    void on_insert(const BlockHash& key, const PrefixResource&) override {
        entries_.emplace(key, Entry{++clock_, std::nullopt});
    }

    void on_access(const BlockHash& key) override {
        auto it = entries_.find(key);
        if (it == entries_.end()) return;
        it->second.last_used = ++clock_;
        if (it->second.position) {
            evictable_.erase(*it->second.position);
            it->second.position = evictable_.emplace(it->second.last_used, &it->first).first;
        }
    }

    void on_evictable(const BlockHash& key) override {
        auto it = entries_.find(key);
        if (it == entries_.end() || it->second.position) return;
        it->second.position = evictable_.emplace(it->second.last_used, &it->first).first;
    }

    void on_protected(const BlockHash& key) override {
        auto it = entries_.find(key);
        if (it == entries_.end() || !it->second.position) return;
        evictable_.erase(*it->second.position);
        it->second.position.reset();
    }

    std::optional<BlockHash> pop_victim() override {
        if (evictable_.empty()) return std::nullopt;
        const auto first = evictable_.begin();
        const BlockHash victim = *first->second;
        evictable_.erase(first);
        entries_.erase(victim);
        return victim;
    }

    std::size_t evictable_count() const override { return evictable_.size(); }

private:
    using EvictableSet = std::set<std::pair<std::uint64_t, const BlockHash*>>;

    struct Entry {
        std::uint64_t last_used = 0;
        std::optional<EvictableSet::iterator> position;
    };

    std::uint64_t clock_ = 0;
    std::unordered_map<BlockHash, Entry, BlockHashHasher> entries_;
    EvictableSet evictable_;
};

}  // namespace

std::unique_ptr<EvictionPolicy> make_lru_eviction_policy() { return std::make_unique<LruEvictionPolicy>(); }

}  // namespace laoyao::infer
