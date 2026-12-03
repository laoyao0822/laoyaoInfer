#pragma once

#include "kv_manager/prefix_manager/components/full.h"
#include "kv_manager/prefix_manager/components/linear_state.h"
#include "kv_manager/prefix_manager/components/swa.h"

#include <cstddef>
#include <variant>

namespace laoyao::infer {

class CacheGroup {
public:
    // 创建依赖全部历史 KV 页的 Full Attention 组。
    static CacheGroup full();
    // 按恢复所需的窗口长度创建 SWA 组，单位为 token。
    static CacheGroup swa(std::size_t window_tokens);
    // 按可保存快照的 token 间隔创建 KDA 组。
    static CacheGroup kda(std::size_t checkpoint_interval);

    // 判断恢复时是否要求从序列起点到当前页连续就绪。
    bool needs_full_prefix() const {
        return std::visit([](const auto& rule) { return rule.needs_full_prefix; }, rule_);
    }
    // 判断发布子页时是否需要阻止直接父页被提前淘汰。
    bool protects_parent() const {
        return std::visit([](const auto& rule) { return rule.protects_parent; }, rule_);
    }
    // 检查候选页末是否符合本组的发布规则。
    bool can_publish(std::size_t end) const;
    // 返回恢复此页末所需的连续槽位数，KDA 只需末端快照。
    std::size_t required_pages(std::size_t prefix_pages, std::size_t page_size) const;
    // 由本组规则判断槽位当前是否具备淘汰资格。
    bool can_evict(std::size_t pins, std::size_t children) const;

private:
    using Rule = std::variant<detail::FullGroup, detail::SwaGroup, detail::LinearStateGroup>;
    // 每个缓存组按值持有自己的发布与恢复规则。
    explicit CacheGroup(Rule rule) : rule_(rule) {}

    Rule rule_;
};

}  // namespace laoyao::infer
