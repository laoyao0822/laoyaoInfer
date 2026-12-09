#pragma once

#include "kv_manager/kv_manager.h"

#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace laoyao::infer::test {

inline bool prepare_one(KVManager& kv, const std::string& request_id, std::size_t target_tokens,
                        std::span<const PoolId> target_pools = {},
                        std::vector<std::shared_ptr<const MigrationLease>>* promotions = nullptr) {
    const std::array reqs{KVManager::StepRequest{request_id, 0, target_tokens}};
    return kv.prepare(reqs, target_pools, promotions).admitted == 1;
}

}  // namespace laoyao::infer::test
