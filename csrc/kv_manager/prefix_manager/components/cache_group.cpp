#include "kv_manager/prefix_manager/components/cache_group.h"

namespace laoyao::infer {

// 创建要求整个历史前缀连续就绪的缓存组。
CacheGroup CacheGroup::full() { return CacheGroup{detail::FullGroup{}}; }

// 按窗口长度创建 SWA 组。
CacheGroup CacheGroup::swa(std::size_t window_tokens) {
    return CacheGroup{detail::SwaGroup{window_tokens}};
}

// KDA 使用固定间隔的线性状态快照。
CacheGroup CacheGroup::kda(std::size_t checkpoint_interval) {
    return CacheGroup{detail::LinearStateGroup{checkpoint_interval}};
}

// 由本组的规则判断能否发布到指定页末。
bool CacheGroup::can_publish(std::size_t end) const {
    return std::visit([end](const auto& rule) { return rule.can_publish(end); }, rule_);
}

// 由本组的规则计算恢复当前页末所需的连续槽位数。
std::size_t CacheGroup::required_pages(std::size_t prefix_pages, std::size_t page_size) const {
    return std::visit([prefix_pages, page_size](const auto& rule) {
        return rule.required_pages(prefix_pages, page_size);
    }, rule_);
}

// 由本组的规则判断槽位当前是否具备淘汰资格。
bool CacheGroup::can_evict(std::size_t pins, std::size_t children) const {
    return std::visit([pins, children](const auto& rule) { return rule.can_evict(pins, children); }, rule_);
}

}  // namespace laoyao::infer
