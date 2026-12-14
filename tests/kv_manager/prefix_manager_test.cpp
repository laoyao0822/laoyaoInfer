#include "../scheduler/check.h"
#include "kv_manager/prefix_manager/prefix_manager.h"

#include <array>
#include <map>
#include <memory>
#include <unordered_map>
#include <utility>

using namespace laoyao::infer;

namespace {

constexpr std::array<std::int32_t, 18> tokens{1, 2, 3, -4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};

PrefixResource page(std::size_t group_id, std::size_t end, PageId page_id) {
    return {group_id, end, {{0, page_id}}};
}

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
    for (std::size_t end = 4; end <= 16; end += 4) CHECK(cache.publish(chain, page(0, end, end)));
    CHECK(!cache.publish(chain, page(0, 18, 18)));
    CHECK(!cache.publish(chain, {0, 4, {}}));
    CHECK(!cache.publish(chain, page(2, 12, 212)));
    CHECK(cache.publish(chain, page(2, 8, 208)));
    CHECK(cache.publish_and_pin({chain.pages()[3], 2}, page(2, 16, 216)).accepted);
    CHECK(cache.publish(chain, page(3, 16, 316)));
    CHECK(cache.publish(chain, page(1, 16, 116)));
    const auto miss = cache.match_and_pin(chain);
    CHECK(miss.matched_tokens == 0 && miss.pin.size() == 0);
    CHECK(cache.publish(chain, page(1, 12, 112)));

    auto [matched_tokens, pin] = cache.match_and_pin(chain);
    const PrefixResource expected[] = {page(0, 4, 4),   page(0, 8, 8),   page(0, 12, 12), page(0, 16, 16),
                                       page(1, 12, 112), page(1, 16, 116), page(2, 16, 216), page(3, 16, 316)};
    CHECK(matched_tokens == 16 && pin.size() == std::size(expected));
    for (std::size_t i = 0; i < pin.size(); ++i) CHECK(pin[i] == expected[i]);
    CHECK(cache.evict(2, 10) == std::vector<PrefixResource>{page(2, 8, 208)});
    CHECK(cache.evict(1, 10).empty());
}

// 验证发布前检查和按键发布共用整页、组号、快照间隔与非空物理页限制。
void publication_checks_group_boundaries() {
    PrefixManager cache(4, {CacheGroup::full(), CacheGroup::swa(8), CacheGroup::kda(8)});
    CHECK(cache.can_publish(4, 0) && cache.can_publish(4, 1) && cache.can_publish(8, 2));
    const PrefixResource invalid[] = {page(0, 0, 7), page(0, 6, 7), page(2, 4, 7), page(3, 8, 7)};
    for (const auto& resource : invalid) {
        const PrefixKey key{{}, resource.group_id};
        CHECK(!cache.can_publish(resource.end, resource.group_id));
        auto result = cache.publish_and_pin(key, resource);
        CHECK(!result.accepted && result.pin.size() == 0);
    }
    const PrefixKey valid_key{{}, 0};
    auto empty_pages = cache.publish_and_pin(valid_key, {0, 4, {}});
    CHECK(!empty_pages.accepted && empty_pages.pin.size() == 0);
}

// 验证整段尚不可恢复时仍可单独保护跨池分片的就绪页，重复发布沿用原物理页。
void exact_pins_protect_the_canonical_slot() {
    BlockHashChain chain(4, "exact");
    chain.extend(std::span(tokens).first(8));
    PrefixManager cache(4, {CacheGroup::full(), CacheGroup::kda(8)});
    const PrefixKey key{chain.pages()[1], 0};
    // 一个逻辑槽覆盖多个池，池内页号可以相同，一个池也可以贡献多页。
    const PrefixResource canonical{.group_id = 0, .end = 8, .pages = {{2, 7}, {5, 7}, {5, 3}}};
    CHECK(cache.publish(chain, page(0, 4, 17)));
    auto first = cache.publish_and_pin(key, canonical);
    CHECK(first.accepted && first.pin.size() == 1 && first.pin[0] == canonical);
    const auto match = cache.match_and_pin(chain);
    CHECK(match.matched_tokens == 0 && match.pin.size() == 0);
    CHECK(cache.pin_ready({key.hash, 1}).size() == 0);
    auto reader = cache.pin_ready(key);
    CHECK(reader.size() == 1 && reader[0] == canonical);
    cache.unpin(first.pin);
    CHECK(cache.evict(0, 2) == std::vector<PrefixResource>{page(0, 4, 17)});

    auto mismatch = cache.publish_and_pin(key, page(1, 8, 99));
    CHECK(!mismatch.accepted && mismatch.pin.size() == 0);
    auto duplicate = cache.publish_and_pin(key, page(0, 8, 99));
    CHECK(!duplicate.accepted && duplicate.pin.size() == 1 && duplicate.pin[0] == canonical);
    cache.unpin(reader);
    CHECK(cache.evict(0, 1).empty());
    cache.unpin(duplicate.pin);
    CHECK(cache.evict(0, 1) == std::vector<PrefixResource>{canonical} && cache.pin_ready(key).size() == 0);
}

// 验证共享引用逐次释放，策略只能淘汰已解除全部 pin 的资源。
void pins_and_eviction_follow_resource_lifetimes() {
    BlockHashChain chain(4, "full");
    chain.extend(std::span(tokens).first(8));
    BlockHashChain head(4, "full");
    head.extend(std::span(tokens).first(4));
    PrefixManager cache(4, {CacheGroup::full()});
    CHECK(cache.publish(chain, page(0, 4, 17)));
    CHECK(cache.publish(chain, page(0, 8, 42)));
    auto b = cache.match_and_pin(head);
    {
        auto c = cache.match_and_pin(head);
        cache.unpin(b.pin);
        CHECK(b.matched_tokens == 4 && b.pin.size() == 0);
        CHECK(!cache.publish(chain, page(0, 4, 99)));
        CHECK(c.pin[0] == page(0, 4, 17) && cache.evict(0, 8) == std::vector<PrefixResource>{page(0, 8, 42)});
        CHECK(cache.evict(0, 1).empty());
    }
    CHECK(cache.match_and_pin(chain, 4).matched_tokens == 0);
    CHECK(cache.match_and_pin(chain).matched_tokens == 4);
    CHECK(cache.publish(chain, page(0, 8, 43)));
    CHECK(cache.match_and_pin(chain, 4).matched_tokens == 8);
    CHECK(cache.match_and_pin(head).matched_tokens == 4);
    CHECK(cache.evict(0, 1) == std::vector<PrefixResource>{page(0, 8, 43)});
    CHECK(cache.evict(0, 1) == std::vector<PrefixResource>{page(0, 4, 17)});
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
    CHECK(deepest.publish(long_branch, page(0, 4, 17)) && deepest.publish(long_branch, page(0, 8, 42)) &&
          deepest.publish(long_branch, page(0, 12, 63)) && deepest.publish(short_branch, page(0, 8, 99)));
    // 两支叶页分别为 end=12 和 end=8，自定义策略优先淘汰更深的 end=12。
    CHECK(deepest.evict(0, 1) == std::vector<PrefixResource>{page(0, 12, 63)});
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
        CHECK(cache.publish(a, page(0, end, end)));
        CHECK(cache.publish(a, page(1, end, 100 + end)));
    }
    // 顺序发布后，Full 组必须先淘汰叶页 16，剩余 12 个 token 仍可完整命中。
    CHECK(cache.evict(0, 1) == std::vector<PrefixResource>{page(0, 16, 16)});
    CHECK(cache.match_and_pin(a).matched_tokens == 12);
    // SWA 组无父子依赖，仍优先淘汰最旧的页 4。
    CHECK(cache.evict(1, 1) == std::vector<PrefixResource>{page(1, 4, 104)});

    // 分叉前缀：共享根页 4，分支 A 为 4->8->12（更旧），分支 B 为 4->8'（更新）。
    CHECK(cache.publish(b, page(0, 8, 208)));
    CHECK(cache.publish(b, page(1, 8, 218)));
    CHECK(cache.evict(0, 1) == std::vector<PrefixResource>{page(0, 12, 12)});
    CHECK(cache.evict(0, 1) == std::vector<PrefixResource>{page(0, 8, 8)});
    // 此时分支 B 仍依赖根页 4，必须先淘汰 8' 再淘汰根页 4。
    CHECK(cache.match_and_pin(b).matched_tokens == 8);
    CHECK(cache.evict(0, 2) == std::vector<PrefixResource>({page(0, 8, 208), page(0, 4, 4)}));
    CHECK(cache.evict(0, 1).empty());

    // 独立双链：淘汰冷链叶页后解锁的冷父页仍保留原访问时间，不会误删更热链的叶页。
    auto cold_tokens = tokens;
    cold_tokens[0] = -50;
    BlockHashChain hot(4, "lru-recency");
    hot.extend(std::span(tokens).first(8));
    BlockHashChain cold(4, "lru-recency");
    cold.extend(std::span(cold_tokens).first(8));
    PrefixManager recency(4, {CacheGroup::full()});
    CHECK(recency.publish(hot, page(0, 4, 1)) && recency.publish(hot, page(0, 8, 2)));
    CHECK(recency.publish(cold, page(0, 4, 3)) && recency.publish(cold, page(0, 8, 4)));
    CHECK(recency.match_and_pin(hot).matched_tokens == 8);
    CHECK(recency.evict(0, 2) == std::vector<PrefixResource>({page(0, 8, 4), page(0, 4, 3)}));
    CHECK(recency.match_and_pin(hot).matched_tokens == 8);

    // publish_and_pin 传入父哈希时同样建立父子保护。
    CHECK(cache.publish(a, page(0, 4, 4)));
    auto child = cache.publish_and_pin({a.pages()[1], 0}, page(0, 8, 8), a.pages()[0]);
    CHECK(child.accepted && cache.evict(0, 1).empty());
    cache.unpin(child.pin);
    CHECK(cache.evict(0, 2) == std::vector<PrefixResource>({page(0, 8, 8), page(0, 4, 4)}));
}

void multimodal_block_hash_isolates_images_and_tracks_decode_tail() {
    auto make_hash = [](std::uint8_t v) {
        BlockHash h{};
        h.fill(v);
        return h;
    };
    const std::vector<std::int32_t> tokens = {10, 11, 99, 99, 99, 99, 20, 21, 30, 31, 32, 33};

    // 1. 纯文本空 spans 与默认调用字节全等；图片页使用 tag=2 隔离同 token 碰撞。
    BlockHashChain plain(4, "mm-ns");
    plain.extend(tokens);
    BlockHashChain plain_empty(4, "mm-ns");
    plain_empty.extend(tokens, {});
    CHECK(std::ranges::equal(plain.pages(), plain_empty.pages()));

    const std::vector<MultimodalSpan> img_a = {{make_hash(0xAA), 2, 4}};
    const std::vector<MultimodalSpan> img_b = {{make_hash(0xBB), 2, 4}};
    BlockHashChain chain_a(4, "mm-ns");
    chain_a.extend(tokens, img_a);
    BlockHashChain chain_b(4, "mm-ns");
    chain_b.extend(tokens, img_b);
    CHECK(chain_a.pages().size() == 3);
    CHECK(chain_a.pages()[0] != plain.pages()[0]);
    CHECK(chain_a.pages()[0] != chain_b.pages()[0]);
    CHECK(chain_a.pages()[1] != chain_b.pages()[1]);
    // 图片之后的纯文本页通过链式 parent_hash 继承前置图片指纹。
    CHECK(chain_a.pages()[2] != chain_b.pages()[2]);

    // 2. 同图不同偏移/长度均产生不同哈希。
    const std::vector<MultimodalSpan> img_a_shifted = {{make_hash(0xAA), 3, 4}};
    const std::vector<MultimodalSpan> img_a_shorter = {{make_hash(0xAA), 2, 3}};
    BlockHashChain chain_shifted(4, "mm-ns");
    chain_shifted.extend(tokens, img_a_shifted);
    BlockHashChain chain_shorter(4, "mm-ns");
    chain_shorter.extend(tokens, img_a_shorter);
    CHECK(chain_a.pages()[0] != chain_shifted.pages()[0]);
    CHECK(chain_a.pages()[0] != chain_shorter.pages()[0]);

    // 3. 尾页含图片截断，在后续 Decode extend(longer_tokens) 无参数续算时保持与全量建链字节全等。
    BlockHashChain incremental(4, "mm-ns");
    incremental.extend(std::span(tokens).first(6), img_a);  // 仅满 1 页 [0, 4)，[4, 6) 尾页含图尚未满页
    CHECK(incremental.pages().size() == 1);
    incremental.extend(tokens);  // Decode 补满第 2、3 页，沿用已绑定 img_a
    CHECK(std::ranges::equal(incremental.pages(), chain_a.pages()));

    // 4. 非法 span 与篡改已哈希历史页均 fail-fast。
    auto expect_throw = [](auto fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    };
    const std::vector<MultimodalSpan> zero_len = {{make_hash(1), 0, 0}};
    const std::vector<MultimodalSpan> overlapping = {{make_hash(1), 1, 3}, {make_hash(2), 3, 2}};
    expect_throw([&] { BlockHashChain(4, "mm-ns").extend(tokens, zero_len); });
    expect_throw([&] { BlockHashChain(4, "mm-ns").extend(tokens, overlapping); });
    expect_throw([&] { incremental.extend(tokens, img_b); });
}

}  // namespace

// 运行页哈希、混合前缀恢复和 pin 生命周期的测试。
int main() {
    chained_hashes_use_only_complete_pages();
    hybrid_match_pins_only_the_recovery_set();
    publication_checks_group_boundaries();
    exact_pins_protect_the_canonical_slot();
    pins_and_eviction_follow_resource_lifetimes();
    full_lru_evicts_leaves_before_ancestors();
    multimodal_block_hash_isolates_images_and_tracks_decode_tail();
}
