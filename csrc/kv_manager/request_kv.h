#pragma once

#include "kv_manager/components/cache_group.h"
#include "kv_manager/prefix_manager/block_hash.h"
#include "kv_manager/types/kv_exchange.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace laoyao::infer {

// 单条请求在当前实例上的 KV 账本，保存前缀哈希链、当前租约、已确认进度及各缓存组槽位状态。
struct RequestKV {
    explicit RequestKV(BlockHashChain chain, std::span<const CacheGroup> layout = {})
        : chain(std::move(chain)),
          published_pins(layout.size()),
          transient_pins(layout.size()),
          replaced_snapshot_keys(layout.size()) {
        groups.reserve(layout.size());
        for (const auto& group : layout) groups.push_back(group.make_request_kv());
    }

    std::size_t page_size() const { return chain.page_size(); }

    // 交出并清空本请求在全部缓存组上持有的物理页及已发布槽位 pin，用于请求退出时归还物理引用。
    [[nodiscard]] SlotPages take_all_pages() {
        SlotPages pages;
        for (auto& group : groups) {
            auto group_pages = group.take_all_pages();
            pages.insert(pages.end(), group_pages.begin(), group_pages.end());
        }
        for (auto& pins : published_pins) pins.clear();
        for (auto& pin : transient_pins) pin = PrefixPin{};
        return pages;
    }

    [[nodiscard]] std::size_t decode_prepared_until() const {
        auto limit = std::numeric_limits<std::size_t>::max();
        const auto ps = page_size();
        for (const auto& group : groups) {
            limit = std::min(limit, group.decode_prepared_until(confirmed_tokens, ps));
        }
        return limit;
    }

    [[nodiscard]] std::size_t decode_confirm_at() const {
        auto next = std::numeric_limits<std::size_t>::max();
        const auto ps = page_size();
        for (const auto& group : groups) {
            next = std::min(next, group.decode_confirm_at(confirmed_tokens, ps));
        }
        return next;
    }

    BlockHashChain chain;
    kv::Grant grant{};
    std::size_t confirmed_tokens = 0;
    std::uint64_t version = 0;
    std::vector<GroupKV> groups;
    // 保护本请求通过 confirm() 刚发布且仍在块表中的槽位，避免存活期间被无意义淘汰；裁剪或退出时自动解除。
    std::vector<std::unordered_map<std::size_t, PrefixPin>> published_pins;
    // 保护正在被本请求 restore_from 引用读取的刚发布快照（如 Decode COW 轮转旧槽），随 restore_from 裁剪或退出解除。
    std::vector<PrefixPin> transient_pins;
    // 记录该组最近一次声明 replace_previous 的已发布快照键，下次发布同类新快照时按需清理旧键。
    std::vector<std::optional<PrefixKey>> replaced_snapshot_keys;
};

}  // namespace laoyao::infer
