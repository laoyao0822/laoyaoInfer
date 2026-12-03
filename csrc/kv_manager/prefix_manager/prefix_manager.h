#pragma once

#include "kv_manager/prefix_manager/block_hash.h"
#include "kv_manager/prefix_manager/components/cache_group.h"
#include "kv_manager/prefix_manager/eviction_policy/eviction_policy.h"
#include "kv_manager/prefix_manager/prefix_resource.h"
#include "kv_manager/prefix_pin.h"

#include <memory>
#include <span>
#include <vector>

namespace laoyao::infer {

struct PrefixMatch {
    std::size_t matched_tokens = 0;
    PrefixPin pin;
};

struct PrefixPublishResult {
    bool accepted = false;
    PrefixPin pin;
};

struct PrefixPublishBatchResult {
    bool accepted = false;
    std::vector<PrefixPin> pins;
};

// 发布与匹配使用的哈希链和本实例的索引共用同一逻辑页大小。
class PrefixManager {
public:
    // 创建本实例的前缀索引，各组按传入顺序编号。
    PrefixManager(std::size_t page_size, std::vector<CacheGroup> groups, EvictionPolicy policy = least_recently_used);
    // 禁用复制构造，使一个索引只有一个管理入口。
    PrefixManager(const PrefixManager&) = delete;
    // 禁用复制赋值，保留管理器与实例索引的绑定。
    PrefixManager& operator=(const PrefixManager&) = delete;

    // 检查缓存组和页末是否符合本实例的发布规则。
    [[nodiscard]] bool can_publish(std::size_t end, std::size_t group_id) const;
    // 调用方只发布已确认且本地就绪的资源。成功时索引接收一份引用，重复发布保留原句柄。
    [[nodiscard]] bool publish(const BlockHashChain& chain, std::size_t end, std::size_t group_id, std::uint64_t handle);
    // 直接登记完整资源，pin 与淘汰都可取回同一份物理位置。
    [[nodiscard]] bool publish(const BlockHashChain& chain, PrefixResource resource);
    // 返回最长可恢复前缀的 token 数，并保护恢复所需的资源。
    [[nodiscard]] PrefixMatch match_and_pin(const BlockHashChain& chain);
    // 保护键对应的已发布槽位，缺失时返回空凭据。
    [[nodiscard]] PrefixPin pin_ready(const PrefixKey& key);
    // 发布并保护该槽，重复提交时返回原资源的 pin，参数无效时返回空结果。
    [[nodiscard]] PrefixPublishResult publish_and_pin(const PrefixKey& key, PrefixResource resource);
    // 一次发布，为每个接收者取得独立的 pin。数量为零时返回空结果。
    [[nodiscard]] PrefixPublishBatchResult publish_and_pin(const PrefixKey& key, PrefixResource resource,
                                                           std::size_t pin_count);
    // 提前归还本凭据持有的引用，其他持有者仍可使用相同资源。
    static void unpin(PrefixPin& pin) noexcept { pin.release(); }
    // 返回撤销的索引引用，由 KVAllocator 判断物理资源何时可复用。
    [[nodiscard]] std::vector<PrefixResource> evict(std::size_t group_id, std::size_t count);

private:
    // 检查键与资源的组号及页末是否有效。
    bool valid_publication(const PrefixKey& key, const PrefixResource& resource) const {
        return key.group_id == resource.group_id && can_publish(resource.end, key.group_id);
    }
    // 为各空凭据分配槽位空间，再登记资源并取得引用。
    bool publish_to_pins(const BlockHash& hash, PrefixResource resource, std::span<PrefixPin> pins);
    std::shared_ptr<detail::PrefixIndex> index_;
};

}  // namespace laoyao::infer
