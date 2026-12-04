#pragma once

#include "kv_manager/prefix_manager/block_hash.h"
#include "kv_manager/types/kv_exchange.h"

namespace laoyao::infer {

// 单条请求在当前实例上的 KV 记录，保存前缀哈希链与当前租约。
struct RequestKV {
    BlockHashChain chain;
    kv::Grant grant{};
};

}  // namespace laoyao::infer
