#include "kv_manager/prefix_manager/components/cache_group.h"

#include <algorithm>
#include <stdexcept>

namespace laoyao::infer {

// 创建要求整个历史前缀连续就绪的缓存组。
CacheGroup CacheGroup::full() { return {Kind::Full, 0}; }

// 校验窗口长度并创建 SWA 组，窗口以 token 为单位。
CacheGroup CacheGroup::swa(std::size_t window_tokens) {
    if (window_tokens == 0) throw std::invalid_argument("SWA window must be positive");
    return {Kind::Swa, window_tokens};
}

// 校验快照间隔并创建 KDA 组，间隔以 token 为单位。
CacheGroup CacheGroup::kda(std::size_t checkpoint_interval) {
    if (checkpoint_interval == 0) throw std::invalid_argument("KDA checkpoint interval must be positive");
    return {Kind::Kda, checkpoint_interval};
}

// Full 和 SWA 可发布任一完整页，KDA 还要对齐快照间隔。
bool CacheGroup::can_publish(std::size_t end) const {
    return kind_ != Kind::Kda || end % tokens_ == 0;
}

// 按组计算恢复范围，SWA 窗口向上取整为页数，并以已有前缀长度为限。
std::size_t CacheGroup::required_pages(std::size_t prefix_pages, std::size_t page_size) const {
    switch (kind_) {
    case Kind::Full: return prefix_pages;
    case Kind::Swa: return std::min(prefix_pages, 1 + (tokens_ - 1) / page_size);
    case Kind::Kda: return 1;
    }
    throw std::logic_error("unknown prefix cache group");
}

}  // namespace laoyao::infer
