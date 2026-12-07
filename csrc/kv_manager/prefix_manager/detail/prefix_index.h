#pragma once

#include "kv_manager/components/cache_group.h"
#include "kv_manager/prefix_manager/block_hash.h"
#include "kv_manager/prefix_manager/eviction_policy/eviction_policy.h"

#include <cstddef>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace laoyao::infer::detail {

struct PrefixSlot {
    const BlockHash* key = nullptr;
    PrefixResource resource{};
    std::size_t pins = 0;
    PrefixSlot* parent = nullptr;  // 需要保护父页的组指向直接父页。
    std::size_t children = 0;      // 当前仍在缓存中的直接子页数。
    bool evictable = false;        // 当前是否满足 Drop 淘汰资格（已登记在策略的可淘汰集合中）。
    bool demotable = false;        // 当前是否满足无 pin 降级资格（可从 HBM 迁往共享 DRAM，不破坏父子链）。
};

struct PrefixEntry {
    // 为该页边界上的每个缓存组创建一个空槽。
    explicit PrefixEntry(std::size_t group_count) : slots(group_count) {}
    std::vector<PrefixSlot> slots;
};

struct PrefixIndex {
    // 按实例布局建立前缀表，并为每个缓存组创建独立的淘汰策略实例。
    PrefixIndex(std::size_t page_size, std::vector<CacheGroup> groups, EvictionPolicyFactory policy_factory);
    // 检查页末是否对齐整页并满足该组的发布规则。
    bool valid_end(std::size_t end, const CacheGroup& group) const {
        return end != 0 && end % page_size == 0 && group.can_publish(end);
    }
    // 在索引锁内登记已校验的资源，返回实际槽位及是否接收了新引用。
    std::pair<PrefixSlot*, bool> insert_slot(const BlockHash& hash, PrefixResource resource,
                                             const BlockHash* parent = nullptr);
    // 调用方持有索引锁。返回最长可恢复路径；allowed_pools 非空时仅接受全部物理页均落在该集合内的槽位。
    std::vector<PrefixEntry*> match_path(std::span<const BlockHash> hashes,
                                         std::span<const PoolId> allowed_pools = {});
    // 根据组件规则同步槽位在淘汰策略中的可淘汰状态。
    void sync_evictable(PrefixSlot& slot);
    // 为一个已发布槽位增加持有引用，按需通知淘汰策略发生访问。
    void acquire(PrefixSlot& slot, bool record_access = true);
    // 归还一个槽位引用，满足组件淘汰条件时恢复淘汰资格。
    void release(PrefixSlot& slot);

    const std::size_t page_size;
    const std::vector<CacheGroup> groups;
    std::unordered_map<BlockHash, PrefixEntry, BlockHashHasher> entries;
    std::vector<std::unique_ptr<EvictionPolicy>> policies;
    std::mutex mutex;
};

}  // namespace laoyao::infer::detail
