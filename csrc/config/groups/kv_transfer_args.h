#pragma once

#include <stdexcept>
#include <string>

namespace laoyao::infer {

class Options;

// 跨实例 KV 传输配置：backend 留空时默认关闭（零开销、不建异步传输通道、不加载 NIXL）；"fake" 启用单边压测用合成交接。
struct KVTransferArgs {
    std::string backend = "";            // ""（关闭）| "nixl" | "fake"
    std::string direction = "read";      // "read"（RDMA READ）| "write"（RDMA WRITE）
    int export_ttl_ms = 30000;           // 源端导出租约 TTL（毫秒）
    int rpc_timeout_ms = 5000;           // 控制面 gRPC 超时（毫秒）
    std::string advertise_address = "";  // 可选：显式对外广播地址（留空时由绑定端口自动推导）
    std::string instance_id = "";        // 可选：实例唯一标识（留空时自动生成）

    bool operator==(const KVTransferArgs&) const = default;
};

inline void validate_kv_transfer_args(const KVTransferArgs& args) {
    if (!args.backend.empty() && args.backend != "nixl" && args.backend != "fake") {
        throw std::invalid_argument("unsupported kv_transfer.backend: " + args.backend);
    }
    if (args.direction != "read" && args.direction != "write") {
        throw std::invalid_argument("kv_transfer.direction must be 'read' or 'write'");
    }
    if (args.export_ttl_ms <= 0 || args.rpc_timeout_ms <= 0) {
        throw std::invalid_argument("kv_transfer export_ttl_ms and rpc_timeout_ms must be positive");
    }
}

void register_kv_transfer_args(Options& options, KVTransferArgs& args);

}  // namespace laoyao::infer
