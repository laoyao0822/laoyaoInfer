#pragma once

#include <cstddef>

namespace laoyao::infer {

// KVManager 可观测事件接口（纯头文件、零外部依赖；单测或关闭指标时传 nullptr）。
class KVObserver {
public:
    virtual ~KVObserver() = default;
    virtual void on_prefix_hit(std::size_t hit_tokens) = 0;
    virtual void on_watermark_demote(std::size_t pages) = 0;
    virtual void on_watermark_drop(std::size_t pages) = 0;
    virtual void on_dram_promote(std::size_t pages) = 0;
};

}  // namespace laoyao::infer
