#pragma once

#include "kv_transfer/transfer_types.h"

#include <span>
#include <vector>

namespace laoyao::infer {

// 跨实例 KV 拓扑与字节偏移翻译器（纯控制面规划，零数据面依赖）。
// 首期支持：同构 TP 全部架构（Full / SWA / KDA）与 tp_shared == true 的任意异构 TP；未支持组合 fail-fast。
class TransferPlanner {
public:
    // 校验源端与目标端静态拓扑、缓存组布局及命名空间是否兼容；不兼容直接抛异常。
    static void validate_compatible(const PeerTransportInfo& src, const PeerTransportInfo& dst);

    // 将全局池页级拷贝意图翻译为各 rank 物理池字节偏移的 RemoteCopyOp 列表。
    [[nodiscard]] static std::vector<RemoteCopyOp> plan(const PeerTransportInfo& src, const PeerTransportInfo& dst,
                                                        std::span<const PageCopyPair> pairs,
                                                        TransferDirection direction);
};

}  // namespace laoyao::infer
