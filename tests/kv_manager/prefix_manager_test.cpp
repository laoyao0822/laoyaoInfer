#include "../scheduler/check.h"
#include "kv_manager/prefix_manager/prefix_manager.h"

#include <array>
#include <exception>
#include <type_traits>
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

    // 用页末位置最大的资源优先淘汰，验证排序策略可替换。
    PrefixManager deepest(4, {CacheGroup::full()}, [](const EvictionCandidate& a, const EvictionCandidate& b) noexcept {
        return a.resource.end > b.resource.end;
    });
    CHECK(deepest.publish(chain, 4, 0, 17) && deepest.publish(chain, 8, 0, 42));
    CHECK(deepest.evict(0, 1) == std::vector<PrefixResource>{{0, 8, 42}});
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
}
