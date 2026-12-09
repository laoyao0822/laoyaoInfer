#pragma once

#include <string_view>

namespace laoyao::infer {

enum class InstanceRole { Prefill, Decode, Hybrid };

[[nodiscard]] constexpr std::string_view role_name(InstanceRole role) noexcept {
    switch (role) {
    case InstanceRole::Prefill: return "prefill";
    case InstanceRole::Decode: return "decode";
    case InstanceRole::Hybrid: return "hybrid";
    }
    return "unknown";
}

}  // namespace laoyao::infer
