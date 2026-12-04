#pragma once

#include "kv_manager/components/cache_group.h"
#include "kv_manager/prefix_manager/block_hash.h"
#include "kv_manager/types/kv_exchange.h"

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace laoyao::infer {

// 单条请求在当前实例上的 KV 账本，保存前缀哈希链、当前租约、已确认进度及各缓存组槽位状态。
struct RequestKV {
    explicit RequestKV(BlockHashChain chain, std::span<const CacheGroup> layout = {}) : chain(std::move(chain)) {
        groups.reserve(layout.size());
        for (const auto& group : layout) groups.push_back(group.make_request_kv());
    }

    std::size_t page_size() const { return chain.page_size(); }

    // 按组取出自上次下发以来的块表与状态增量，供 Engine 打包进 StepPlan。
    [[nodiscard]] std::vector<GroupDelta> take_deltas() {
        std::vector<GroupDelta> deltas;
        deltas.reserve(groups.size());
        for (auto& group : groups) deltas.push_back(group.take_delta());
        return deltas;
    }

    // 交出并清空本请求在全部缓存组上持有的物理页，用于请求退出时归还物理引用。
    [[nodiscard]] SlotPages take_all_pages() {
        SlotPages pages;
        for (auto& group : groups) {
            auto group_pages = group.take_all_pages();
            pages.insert(pages.end(), group_pages.begin(), group_pages.end());
        }
        return pages;
    }

    BlockHashChain chain;
    kv::Grant grant{};
    std::size_t confirmed_tokens = 0;
    std::vector<GroupKV> groups;
};

}  // namespace laoyao::infer
