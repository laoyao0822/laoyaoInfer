#pragma once

#include "kv_manager/prefix_manager/block_hash.h"
#include "kv_manager/prefix_manager/components/cache_group.h"
#include "kv_manager/prefix_manager/eviction_policy/eviction_policy.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <set>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace laoyao::infer::detail {

struct PrefixSlot;

struct SlotOrder {
    EvictionPolicy before;
    // 判断 a 是否应当排在 b 前面被淘汰。
    bool operator()(const PrefixSlot* a, const PrefixSlot* b) const noexcept;
};

using EvictableSlots = std::multiset<PrefixSlot*, SlotOrder>;

struct PrefixSlot {
    const BlockHash* key = nullptr;
    EvictionCandidate candidate{};
    std::size_t pins = 0;
    EvictableSlots::iterator position;
    EvictableSlots::node_type pinned_node;
};

struct PrefixEntry {
    // 为该页边界上的每个缓存组创建一个空槽。
    explicit PrefixEntry(std::size_t group_count) : slots(group_count) {}
    std::vector<PrefixSlot> slots;
};

struct HashBucket {
    // 为完整块哈希计算本地哈希表使用的散列值。
    std::size_t operator()(const BlockHash& hash) const noexcept;
};

struct PrefixIndex {
    // 按实例布局建立前缀表及各组的淘汰顺序。
    PrefixIndex(std::size_t page_size, std::vector<CacheGroup> groups, EvictionPolicy policy);
    // 检查页末是否对齐整页并满足该组的发布规则。
    bool valid_end(std::size_t end, const CacheGroup& group) const {
        return end != 0 && end % page_size == 0 && group.can_publish(end);
    }
    // 在索引锁内登记已校验的资源，返回实际槽位及是否接收了新引用。
    std::pair<PrefixSlot*, bool> insert_slot(const BlockHash& hash, PrefixResource resource);
    // 调用方持有索引锁。返回最长可恢复路径，缺失的条目在对应页保留空位。
    std::vector<PrefixEntry*> match_path(std::span<const BlockHash> hashes);
    // 为一个已发布槽位增加持有引用。
    void acquire(PrefixSlot& slot) noexcept;
    // 归还一个槽位引用，计数归零后恢复淘汰资格。
    void release(PrefixSlot& slot) noexcept;

    const std::size_t page_size;
    const std::vector<CacheGroup> groups;
    std::unordered_map<BlockHash, PrefixEntry, HashBucket> entries;
    std::vector<EvictableSlots> evictable;
    std::uint64_t revision = 0;  // 只有发布和淘汰会改变可查询的页。
    std::uint64_t clock = 0;
    std::mutex mutex;
};

}  // namespace laoyao::infer::detail
