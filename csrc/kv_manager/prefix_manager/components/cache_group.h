#pragma once

#include <cstddef>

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
    bool needs_full_prefix() const { return kind_ == Kind::Full; }
    // 检查候选页末是否符合本组的发布规则。
    bool can_publish(std::size_t end) const;
    // 返回恢复此页末所需的连续槽位数，KDA 只需末端快照。
    std::size_t required_pages(std::size_t prefix_pages, std::size_t page_size) const;

private:
    enum class Kind { Full, Swa, Kda };
    // 保存组类型及其窗口长度或快照间隔，Full 组的参数为零。
    CacheGroup(Kind kind, std::size_t tokens) : kind_(kind), tokens_(tokens) {}

    Kind kind_;
    std::size_t tokens_;
};

}  // namespace laoyao::infer
