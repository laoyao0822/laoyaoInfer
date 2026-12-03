#pragma once

#include "kv_manager/prefix_manager/prefix_resource.h"

namespace laoyao::infer {

struct EvictionCandidate {
    PrefixResource resource;
    std::uint64_t last_used;
};

// 同组候选的严格弱序，排在前面的先淘汰。
using EvictionPolicy = bool (*)(const EvictionCandidate&, const EvictionCandidate&) noexcept;

// 上次使用时间较早的资源优先淘汰。
inline bool least_recently_used(const EvictionCandidate& a, const EvictionCandidate& b) noexcept {
    return a.last_used < b.last_used;
}

}  // namespace laoyao::infer
