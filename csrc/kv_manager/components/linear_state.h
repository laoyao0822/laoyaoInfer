#pragma once

#include <cstddef>
#include <stdexcept>

namespace laoyao::infer::detail {

class LinearStateGroup {
public:
    // 状态快照按固定 token 间隔保存，当前用于 KDA。
    explicit LinearStateGroup(std::size_t checkpoint_interval) : checkpoint_interval_(checkpoint_interval) {
        if (checkpoint_interval == 0) throw std::invalid_argument("KDA checkpoint interval must be positive");
    }

    static constexpr bool needs_full_prefix = false;
    static constexpr bool protects_parent = false;

    // 页末还要对齐快照间隔，才能发布该位置的状态。
    bool can_publish(std::size_t end) const { return end % checkpoint_interval_ == 0; }
    // 从快照续算只需该位置的一份状态。
    std::size_t required_pages(std::size_t, std::size_t) const { return 1; }
    // 状态快照相互独立，未被 pin 即可淘汰。
    bool can_evict(std::size_t pins, std::size_t) const { return pins == 0; }

private:
    std::size_t checkpoint_interval_;
};

}  // namespace laoyao::infer::detail
