#include "../scheduler/check.h"
#include "kv_manager/prefix_manager/prefix_manager.h"

#include <array>
#include <exception>
#include <map>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <utility>

using namespace laoyao::infer;

namespace {

constexpr std::array<std::int32_t, 18> tokens{1, 2, 3, -4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};

template <class Chain>
concept HasPublicTruncate = requires(Chain& chain, std::size_t pages) { chain.truncate(pages); };
static_assert(!HasPublicTruncate<BlockHashChain>);

// 验证整页才生成哈希，前缀分叉或命名空间变化会产生不同的键。
void chained_hashes_use_only_complete_pages() {
    BlockHashChain a(4, "model-A");
    a.extend(std::span(tokens).first(7));
    const BlockHash first{0xae, 0x27, 0x6e, 0x09, 0xd5, 0x80, 0xb8, 0xa4, 0xd6, 0x31, 0x77, 0x58, 0x32, 0x92, 0x4c, 0xeb,
                          0xab, 0x6c, 0xb0, 0x84, 0x6e, 0xcf, 0xb2, 0xde, 0x25, 0x5e, 0xce, 0x8a, 0x24, 0xd0, 0xb9, 0x6f};
    CHECK(a.pages().size() == 1 && a.pages()[0] == first);
    a.extend(tokens);
    BlockHashChain b(4, "model-A");
    auto branch = tokens;
    branch[4] = 0;
    b.extend(branch);
    CHECK(a.pages().size() == 4 && a.pages()[0] == b.pages()[0]);
    CHECK(a.pages()[1] != b.pages()[1] && a.pages()[2] != b.pages()[2]);
    BlockHashChain other(4, "model-B");
    other.extend(tokens);
    CHECK(other.pages()[0] != first);
}

// 验证混合组恢复到位置 16 时，只 pin 所需的 Full 页、SWA 窗口和 KDA 快照。
void hybrid_match_pins_only_the_recovery_set() {
    BlockHashChain chain(4, "hybrid");
    chain.extend(tokens);
    PrefixManager cache(4, {CacheGroup::full(), CacheGroup::swa(8), CacheGroup::kda(8), CacheGroup::swa(1)});
    for (std::size_t end = 4; end <= 16; end += 4) CHECK(cache.publish(chain, end, 0, end));
    CHECK(!cache.publish(chain, 18, 0, 18));
    CHECK(!cache.publish(chain, 12, 2, 212));
    CHECK(cache.publish(chain, 8, 2, 208));
    CHECK(cache.publish_and_pin({chain.pages()[3], 2}, {2, 16, 216}).accepted);
    CHECK(cache.publish(chain, 16, 3, 316));
    CHECK(cache.publish(chain, 16, 1, 116));
    const auto miss = cache.match_and_pin(chain);
    CHECK(miss.matched_tokens == 0 && miss.pin.size() == 0);
    CHECK(cache.publish(chain, 12, 1, 112));

    auto [matched_tokens, pin] = cache.match_and_pin(chain);
    const PrefixResource expected[] = {{0, 4, 4}, {0, 8, 8}, {0, 12, 12}, {0, 16, 16},
                                       {1, 12, 112}, {1, 16, 116}, {2, 16, 216}, {3, 16, 316}};
    CHECK(matched_tokens == 16 && pin.size() == std::size(expected));
    for (std::size_t i = 0; i < pin.size(); ++i) CHECK(pin[i] == expected[i]);
    CHECK(cache.evict(2, 10) == std::vector<PrefixResource>{{2, 8, 208}});
    CHECK(cache.evict(1, 10).empty());
}

// 验证发布前检查和按键发布共用整页、组号和快照间隔的限制。
void publication_checks_group_boundaries() {
    PrefixManager cache(4, {CacheGroup::full(), CacheGroup::swa(8), CacheGroup::kda(8)});
    CHECK(cache.can_publish(4, 0) && cache.can_publish(4, 1) && cache.can_publish(8, 2));
    const PrefixResource invalid[] = {{0, 0, 7}, {0, 6, 7}, {2, 4, 7}, {3, 8, 7}};
    for (const auto& resource : invalid) {
        const PrefixKey key{{}, resource.group_id};
        CHECK(!cache.can_publish(resource.end, resource.group_id));
        auto result = cache.publish_and_pin(key, resource);
        CHECK(!result.accepted && result.pin.size() == 0);
        auto batch = cache.publish_and_pin(key, resource, 2);
        CHECK(!batch.accepted && batch.pins.empty() && cache.pin_ready(key).size() == 0);
    }
}

// 验证批量发布为每个接收者取得独立引用，重复发布仍保护原槽位。
void bulk_publication_pins_each_receiver() {
    static_assert(std::is_nothrow_move_constructible_v<PrefixPublishBatchResult>);
    BlockHashChain chain(4, "handoff");
    chain.extend(std::span(tokens).first(4));
    PrefixManager cache(4, {CacheGroup::full()});
    const PrefixKey key{chain.pages()[0], 0};
    // 一个逻辑槽覆盖两个池，池内页号可以相同，一个池也可以贡献多页。
    const PrefixResource page{.group_id = 0, .end = 4, .pages = {{2, 7}, {5, 7}, {5, 3}}};
    auto none = cache.publish_and_pin(key, page, 0);
    CHECK(!none.accepted && none.pins.empty() && cache.pin_ready(key).size() == 0);
    try {
        (void)cache.publish_and_pin(key, page, std::vector<PrefixPin>{}.max_size() + 1);
        CHECK(false);
    } catch (const std::exception&) {
        CHECK(cache.pin_ready(key).size() == 0);
    }
    auto first = cache.publish_and_pin(key, page, 3);
    CHECK(first.accepted && first.pins.size() == 3);
    for (const auto& pin : first.pins) CHECK(pin.size() == 1 && pin[0].pages == page.pages);
    auto duplicate = cache.publish_and_pin(key, {0, 4, 99}, 2);
    CHECK(!duplicate.accepted && duplicate.pins.size() == 2);
    for (const auto& pin : duplicate.pins) CHECK(pin.size() == 1 && pin[0] == page);

    auto last = std::move(duplicate.pins.back());
    first.pins.clear();
    duplicate.pins.clear();
    CHECK(last.size() == 1 && last[0] == page && cache.evict(0, 1).empty());
    cache.unpin(last);
    CHECK(cache.evict(0, 1) == std::vector<PrefixResource>{page});
}

// 验证整段尚不可恢复时仍可单独保护就绪页，重复发布沿用原句柄。
void exact_pins_protect_the_canonical_slot() {
    BlockHashChain chain(4, "exact");
    chain.extend(std::span(tokens).first(8));
    PrefixManager cache(4, {CacheGroup::full(), CacheGroup::kda(8)});
    const PrefixKey key{chain.pages()[1], 0};
    const PrefixResource page{0, 8, 42};
    CHECK(cache.publish(chain, 4, 0, 17));
    auto first = cache.publish_and_pin(key, page);
    CHECK(first.accepted && first.pin.size() == 1 && first.pin[0] == page);
    const auto match = cache.match_and_pin(chain);
    CHECK(match.matched_tokens == 0 && match.pin.size() == 0);
    CHECK(cache.pin_ready({key.hash, 1}).size() == 0);
    auto reader = cache.pin_ready(key);
    CHECK(reader.size() == 1 && reader[0] == page);
    cache.unpin(first.pin);
    CHECK(cache.evict(0, 2) == std::vector<PrefixResource>{{0, 4, 17}});

    auto mismatch = cache.publish_and_pin(key, {1, 8, 99});
    CHECK(!mismatch.accepted && mismatch.pin.size() == 0);
    auto duplicate = cache.publish_and_pin(key, {0, 8, 99});
    CHECK(!duplicate.accepted && duplicate.pin.size() == 1 && duplicate.pin[0] == page);
    cache.unpin(reader);
    CHECK(cache.evict(0, 1).empty());
    cache.unpin(duplicate.pin);
    CHECK(cache.evict(0, 1) == std::vector<PrefixResource>{page} && cache.pin_ready(key).size() == 0);
}

// 验证共享引用逐次释放，策略只能淘汰已解除全部 pin 的资源。
void pins_and_eviction_follow_resource_lifetimes() {
    BlockHashChain chain(4, "full");
    chain.extend(std::span(tokens).first(8));
    BlockHashChain head(4, "full");
    head.extend(std::span(tokens).first(4));
    PrefixManager cache(4, {CacheGroup::full()});
    CHECK(cache.publish(chain, 4, 0, 17));
    CHECK(cache.publish(chain, 8, 0, 42));
    auto b = cache.match_and_pin(head);
    {
        auto c = cache.match_and_pin(head);
        cache.unpin(b.pin);
        CHECK(b.matched_tokens == 4 && b.pin.size() == 0);
        CHECK(!cache.publish(chain, 4, 0, 99));
        CHECK(c.pin[0].handle == 17 && cache.evict(0, 8) == std::vector<PrefixResource>{{0, 8, 42}});
        CHECK(cache.evict(0, 1).empty());
    }
    CHECK(cache.match_and_pin(chain).matched_tokens == 4);
    CHECK(cache.publish(chain, 8, 0, 43));
    CHECK(cache.match_and_pin(head).matched_tokens == 4);
    CHECK(cache.evict(0, 1) == std::vector<PrefixResource>{{0, 8, 43}});
    CHECK(cache.evict(0, 1) == std::vector<PrefixResource>{{0, 4, 17}});
    CHECK(cache.match_and_pin(chain).pin.size() == 0);

    // 用页末位置最大的叶资源优先淘汰，验证 EvictionPolicy 可按独立策略替换。
    class DeepestFirstPolicy final : public EvictionPolicy {
    public:
        void on_insert(const BlockHash& key, const PrefixResource& resource) override { ends_.emplace(key, resource.end); }
        void on_evictable(const BlockHash& key) override { evictable_.emplace(ends_.at(key), key); }
        void on_protected(const BlockHash& key) override {
            const auto [first, last] = evictable_.equal_range(ends_.at(key));
            for (auto it = first; it != last; ++it) {
                if (it->second == key) {
                    evictable_.erase(it);
                    return;
                }
            }
        }
        std::optional<BlockHash> pop_victim() override {
            if (evictable_.empty()) return std::nullopt;
            const auto first = evictable_.begin();
            const BlockHash victim = first->second;
            evictable_.erase(first);
            ends_.erase(victim);
            return victim;
        }
        std::size_t evictable_count() const override { return evictable_.size(); }

    private:
        std::unordered_map<BlockHash, std::size_t, BlockHashHasher> ends_;
        std::multimap<std::size_t, BlockHash, std::greater<>> evictable_;
    };

    PrefixManager deepest(4, {CacheGroup::full()}, [] { return std::make_unique<DeepestFirstPolicy>(); });
    auto branch_tokens = tokens;
    branch_tokens[4] = -77;
    BlockHashChain short_branch(4, "full");
    short_branch.extend(std::span(branch_tokens).first(8));
    BlockHashChain long_branch(4, "full");
    long_branch.extend(std::span(tokens).first(12));
    CHECK(deepest.publish(long_branch, 4, 0, 17) && deepest.publish(long_branch, 8, 0, 42) &&
          deepest.publish(long_branch, 12, 0, 63) && deepest.publish(short_branch, 8, 0, 99));
    // 两支叶页分别为 end=12 和 end=8，自定义策略优先淘汰更深的 end=12。
    CHECK(deepest.evict(0, 1) == std::vector<PrefixResource>{{0, 12, 63}});
}

// 验证 Full Attention 的 LRU 淘汰从叶页向根页推进，不产生不可命中的孤儿页，且不影响 SWA。
void full_lru_evicts_leaves_before_ancestors() {
    BlockHashChain a(4, "lru-full");
    a.extend(std::span(tokens).first(16));
    auto branch_tokens = tokens;
    branch_tokens[4] = -99;
    BlockHashChain b(4, "lru-full");
    b.extend(std::span(branch_tokens).first(8));

    PrefixManager cache(4, {CacheGroup::full(), CacheGroup::swa(4)});
    for (std::size_t end : {4, 8, 12, 16}) {
        CHECK(cache.publish(a, end, 0, end));
        CHECK(cache.publish(a, end, 1, 100 + end));
    }
    // 顺序发布后，Full 组必须先淘汰叶页 16，剩余 12 个 token 仍可完整命中。
    CHECK(cache.evict(0, 1) == std::vector<PrefixResource>{{0, 16, 16}});
    CHECK(cache.match_and_pin(a).matched_tokens == 12);
    // SWA 组无父子依赖，仍优先淘汰最旧的页 4。
    CHECK(cache.evict(1, 1) == std::vector<PrefixResource>{{1, 4, 104}});

    // 分叉前缀：共享根页 4，分支 A 为 4->8->12（更旧），分支 B 为 4->8'（更新）。
    CHECK(cache.publish(b, 8, 0, 208));
    CHECK(cache.publish(b, 8, 1, 218));
    CHECK(cache.evict(0, 1) == std::vector<PrefixResource>{{0, 12, 12}});
    CHECK(cache.evict(0, 1) == std::vector<PrefixResource>{{0, 8, 8}});
    // 此时分支 B 仍依赖根页 4，必须先淘汰 8' 再淘汰根页 4。
    CHECK(cache.match_and_pin(b).matched_tokens == 8);
    CHECK(cache.evict(0, 2) == std::vector<PrefixResource>({{0, 8, 208}, {0, 4, 4}}));
    CHECK(cache.evict(0, 1).empty());

    // 独立双链：淘汰冷链叶页后解锁的冷父页仍保留原访问时间，不会误删更热链的叶页。
    auto cold_tokens = tokens;
    cold_tokens[0] = -50;
    BlockHashChain hot(4, "lru-recency");
    hot.extend(std::span(tokens).first(8));
    BlockHashChain cold(4, "lru-recency");
    cold.extend(std::span(cold_tokens).first(8));
    PrefixManager recency(4, {CacheGroup::full()});
    CHECK(recency.publish(hot, 4, 0, 1) && recency.publish(hot, 8, 0, 2));
    CHECK(recency.publish(cold, 4, 0, 3) && recency.publish(cold, 8, 0, 4));
    CHECK(recency.match_and_pin(hot).matched_tokens == 8);
    CHECK(recency.evict(0, 2) == std::vector<PrefixResource>({{0, 8, 4}, {0, 4, 3}}));
    CHECK(recency.match_and_pin(hot).matched_tokens == 8);

    // publish_and_pin 传入父哈希时同样建立父子保护。
    CHECK(cache.publish(a, 4, 0, 4));
    auto child = cache.publish_and_pin({a.pages()[1], 0}, {0, 8, 8}, a.pages()[0]);
    CHECK(child.accepted && cache.evict(0, 1).empty());
    cache.unpin(child.pin);
    CHECK(cache.evict(0, 2) == std::vector<PrefixResource>({{0, 8, 8}, {0, 4, 4}}));
}

}  // namespace

// 运行页哈希、混合前缀恢复和 pin 生命周期的测试。
int main() {
    chained_hashes_use_only_complete_pages();
    hybrid_match_pins_only_the_recovery_set();
    publication_checks_group_boundaries();
    exact_pins_protect_the_canonical_slot();
    bulk_publication_pins_each_receiver();
    pins_and_eviction_follow_resource_lifetimes();
    full_lru_evicts_leaves_before_ancestors();
}
