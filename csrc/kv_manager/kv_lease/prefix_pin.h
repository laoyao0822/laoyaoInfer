#pragma once

#include "kv_manager/prefix_manager/prefix_resource.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace laoyao::infer {

namespace detail {
struct PrefixIndex;
struct PrefixSlot;
}

// 保护一个或多个已发布槽位的持有凭据。
class PrefixPin {
public:
    // 创建空凭据。
    PrefixPin() = default;
    // 自动归还这份凭据仍持有的槽位引用。
    ~PrefixPin();
    // 禁用复制构造，避免两份凭据重复归还同一批引用。
    PrefixPin(const PrefixPin&) = delete;
    // 禁用复制赋值，持有权通过移动转交。
    PrefixPin& operator=(const PrefixPin&) = delete;
    // 把源凭据持有的所有槽位转交给新凭据。
    PrefixPin(PrefixPin&&) noexcept = default;
    // 归还当前持有的引用，再接管源凭据。
    PrefixPin& operator=(PrefixPin&& other) noexcept;

    // 返回各组实际被 pin 的槽位总数。
    std::size_t size() const { return slots_.size(); }
    // 按组和页末位置借用第 i 个资源，页列表随槽位受保护。
    const PrefixResource& operator[](std::size_t i) const;

private:
    friend class PrefixManager;
    // 在调用方的索引锁内取得已收集的槽位引用；后台迁址锁页时可关闭 record_access 避免污染 LRU。
    void acquire(const std::shared_ptr<detail::PrefixIndex>& index, bool record_access = true);
    // 归还持有的所有引用，并清空凭据。
    void release() noexcept;
    std::shared_ptr<detail::PrefixIndex> index_;
    std::vector<detail::PrefixSlot*> slots_;
};

}  // namespace laoyao::infer
