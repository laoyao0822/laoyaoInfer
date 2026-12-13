#pragma once

#include "kv_manager/components/cache_group.h"
#include "kv_manager/kv_lease/prefix_pin.h"
#include "kv_manager/prefix_manager/block_hash.h"
#include "kv_manager/prefix_manager/eviction_policy/eviction_policy.h"
#include "kv_manager/prefix_manager/prefix_resource.h"

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace laoyao::infer {

namespace kv {
struct SearchResult;
}

struct PrefixMatch {
    std::size_t matched_tokens = 0;
    PrefixPin pin;
};

struct PrefixPublishResult {
    bool accepted = false;
    PrefixPin pin;
};

// 发布与匹配使用的哈希链和本实例的索引共用同一逻辑页大小。
class PrefixManager {
public:
    // 创建本实例的前缀索引，各组按传入顺序编号。
    PrefixManager(std::size_t page_size, std::vector<CacheGroup> groups,
                  EvictionPolicyFactory policy_factory = make_lru_eviction_policy);
    // 禁用复制构造，使一个索引只有一个管理入口。
    PrefixManager(const PrefixManager&) = delete;
    // 禁用复制赋值，保留管理器与实例索引的绑定。
    PrefixManager& operator=(const PrefixManager&) = delete;

    // 返回本实例配置的缓存组数。
    [[nodiscard]] std::size_t group_count() const;
    // 返回本实例不可变的缓存组配置视图。
    [[nodiscard]] std::span<const CacheGroup> groups() const;
    // 检查缓存组和页末是否符合本实例的发布规则。
    [[nodiscard]] bool can_publish(std::size_t end, std::size_t group_id) const;
    // 直接登记完整资源（至少包含一页物理位置），pin 与淘汰都可取回同一份物理位置。
    [[nodiscard]] bool publish(const BlockHashChain& chain, PrefixResource resource);
    // 返回严格超过 min_tokens 的最长可恢复前缀 token 数，并保护恢复所需的资源；未超过时返回空匹配。
    // 可选 allowed_pools 限制仅接受全部物理页均落在该存储池集合内的槽位。
    [[nodiscard]] PrefixMatch match_and_pin(const BlockHashChain& chain, std::size_t min_tokens = 0,
                                            std::span<const PoolId> allowed_pools = {});
    // 按外部传入的链式 BlockHash[] 匹配并保护最长可恢复前缀（用于跨实例 AcquireSource(prefix)，源端零重算哈希）。
    [[nodiscard]] PrefixMatch match_and_pin(std::span<const BlockHash> page_hashes, std::size_t min_tokens = 0,
                                            std::span<const PoolId> allowed_pools = {});
    // 单次持锁按多个候选存储池集合并行统计各自已发布且可恢复的连续前缀长度（不加 pin、不刷新 LRU）。
    [[nodiscard]] std::vector<std::size_t> match_tokens_by_pools(
        const BlockHashChain& chain, std::span<const std::span<const PoolId>> pool_sets) const;
    // 保护键对应的已发布槽位，缺失或物理页不落入 allowed_pools（非空时）时返回空凭据。
    [[nodiscard]] PrefixPin pin_ready(const PrefixKey& key, std::span<const PoolId> allowed_pools = {});
    // 只读判断指定键是否已发布进前缀索引（不加 pin、不刷新 LRU）。
    [[nodiscard]] bool contains(const PrefixKey& key) const;
    // 为后台原地迁址锁定一个当前无 pin 的已发布槽位（不刷新 LRU 访问时间）；缺失或已有活跃 pin 返回空凭据。
    [[nodiscard]] PrefixPin pin_for_migration(const PrefixKey& key);
    // 发布并保护该槽，重复提交时返回原资源的 pin，参数无效时返回空结果。
    [[nodiscard]] PrefixPublishResult publish_and_pin(const PrefixKey& key, PrefixResource resource,
                                                      std::optional<BlockHash> parent = std::nullopt);
    // 提前归还本凭据持有的引用，其他持有者仍可使用相同资源。
    static void unpin(PrefixPin& pin) noexcept { pin.release(); }
    // 返回该组策略当前可直接淘汰的槽位数；传入 pool 时仅统计驻留在该物理池上的可淘汰槽位。
    [[nodiscard]] std::size_t evictable_count(std::size_t group_id, std::optional<PoolId> pool = std::nullopt) const;
    // 返回该组在指定物理池上当前无活跃 pin（pins == 0、可按需直接或级联淘汰）的缓存槽位数。
    [[nodiscard]] std::size_t unpinned_count(std::size_t group_id, PoolId pool) const;
    // 返回撤销的索引引用，由 KVAllocator 判断物理资源何时可复用；传入 pool 时仅淘汰该池上的槽位。
    [[nodiscard]] std::vector<PrefixResource> evict(std::size_t group_id, std::size_t count,
                                                    std::optional<PoolId> pool = std::nullopt);
    // 按指定键精准淘汰一个当前具备淘汰资格的槽位（供水位 Drop 使用）；不可淘汰或不存在时返回空。
    [[nodiscard]] std::optional<PrefixResource> evict_key(const PrefixKey& key);
    // 原地替换无 pin 槽位的物理页位置（如 HBM <-> DRAM 迁址），保留父子树并返回旧物理页；存在活跃 pin 时拒绝返回空。
    [[nodiscard]] std::optional<std::vector<PhysicalPage>> relocate(const PrefixKey& key,
                                                                    std::vector<PhysicalPage> new_pages);
    // 校验 sole_pin 为该槽位唯一 pin（pins == 1）时原子原地切址并同步释放该 pin，返回旧物理页；若有其他活跃 pin 则拒绝且无副作用。
    [[nodiscard]] std::optional<std::vector<PhysicalPage>> relocate(PrefixPin& sole_pin,
                                                                    std::vector<PhysicalPage> new_pages);
    // 将物理池容量与层级元数据透传给指定缓存组的 EvictionPolicy，返回水位驱逐决策。
    [[nodiscard]] WatermarkDecision plan_watermark(std::size_t group_id, std::span<const PoolCapacity> caps,
                                                   std::span<const PoolMeta> metas) const;

private:
    friend class KVManager;
    // 只在缺少已发布槽位时查询其生产者。空函数表示只查已发布页。
    using PendingLookup = std::function<bool(const PrefixKey&)>;
    // 按组计算一条链的近似就绪长度和可选的待发布长度。
    kv::SearchResult search(const BlockHashChain& chain, const PendingLookup& pending) const;
    // 复制一个哈希下各缓存组的就绪标记，锁忙时近似视为未命中。
    void read_page(const BlockHash& hash, std::span<std::uint8_t> ready) const;
    // 检查键与资源的组号、页末及物理页列表是否有效。
    bool valid_publication(const PrefixKey& key, const PrefixResource& resource) const {
        return key.group_id == resource.group_id && !resource.pages.empty() && can_publish(resource.end, key.group_id);
    }
    std::shared_ptr<detail::PrefixIndex> index_;
};

}  // namespace laoyao::infer
