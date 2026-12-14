#pragma once

#include "engine/plan/execution_plan.h"
#include "engine/types/worker_handshake.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace laoyao::infer::wire {

// 跨进程二进制帧头长度：[4B uint32 payload_size][1B uint8 msg_type]（均为小端）。
inline constexpr std::size_t kFrameHeaderBytes = 5;
inline constexpr std::uint32_t kMaxFramePayloadBytes = 256u * 1024u * 1024u;

enum class MsgType : std::uint8_t {
    HandshakeProbe = 1,       // Worker -> Engine: WorkerSpec
    InitKV = 2,               // Engine -> Worker: KVInitPlan
    InitAck = 3,              // Worker -> Engine: InitAck
    ExecPlan = 4,             // Engine -> Worker: ExecutionPlan
    ExecOutput = 5,           // Worker -> Engine: WorkerOutput
    Shutdown = 6,             // Engine / Transport -> Worker: empty payload
    LoadPeerAgent = 7,        // Transport -> Worker: LoadPeerAgentMsg
    SubmitTransferBatch = 8,  // Transport -> Worker: TransferBatchMsg
    TransferBatchAck = 9,     // Worker -> Transport: TransferBatchAckMsg
};

struct InitAck {
    bool ok = true;
    std::string error = {};
    std::optional<WorkerTransferMeta> transfer_meta = std::nullopt;

    bool operator==(const InitAck&) const = default;
};

struct LoadPeerAgentMsg {
    std::string agent_name;
    std::string agent_metadata;  // 不透明二进制 blob

    bool operator==(const LoadPeerAgentMsg&) const = default;
};

struct TransferSliceOp {
    std::uint64_t local_addr = 0;
    std::uint64_t remote_addr = 0;
    std::uint64_t num_bytes = 0;
    std::uint32_t local_device_id = 0;
    std::uint32_t remote_device_id = 0;
    PoolTier local_tier = PoolTier::DeviceHBM;
    PoolTier remote_tier = PoolTier::DeviceHBM;

    bool operator==(const TransferSliceOp&) const = default;
};

struct TransferBatchMsg {
    std::uint64_t sub_batch_id = 0;
    bool is_write = false;
    std::string remote_agent;
    std::vector<TransferSliceOp> ops = {};

    bool operator==(const TransferBatchMsg&) const = default;
};

struct TransferBatchAckMsg {
    std::uint64_t sub_batch_id = 0;
    bool ok = true;
    std::string error = {};

    bool operator==(const TransferBatchAckMsg&) const = default;
};

// 编码完整帧（含 5 字节帧头）。
[[nodiscard]] std::vector<std::uint8_t> encode_worker_spec(const WorkerSpec& spec);
[[nodiscard]] std::vector<std::uint8_t> encode_kv_init_plan(const KVInitPlan& plan);
[[nodiscard]] std::vector<std::uint8_t> encode_init_ack(const InitAck& ack);
[[nodiscard]] std::vector<std::uint8_t> encode_execution_plan(const ExecutionPlan& plan);
[[nodiscard]] std::vector<std::uint8_t> encode_worker_output(const WorkerOutput& output);
[[nodiscard]] std::vector<std::uint8_t> encode_shutdown();
[[nodiscard]] std::vector<std::uint8_t> encode_load_peer_agent(const LoadPeerAgentMsg& msg);
[[nodiscard]] std::vector<std::uint8_t> encode_transfer_batch(const TransferBatchMsg& msg);
[[nodiscard]] std::vector<std::uint8_t> encode_transfer_batch_ack(const TransferBatchAckMsg& ack);

// 解码帧体 payload（不含 5 字节帧头；长度不匹配或非法枚举值均抛 std::runtime_error）。
[[nodiscard]] WorkerSpec decode_worker_spec(std::span<const std::uint8_t> payload);
[[nodiscard]] KVInitPlan decode_kv_init_plan(std::span<const std::uint8_t> payload);
[[nodiscard]] InitAck decode_init_ack(std::span<const std::uint8_t> payload);
[[nodiscard]] ExecutionPlan decode_execution_plan(std::span<const std::uint8_t> payload);
[[nodiscard]] WorkerOutput decode_worker_output(std::span<const std::uint8_t> payload);
[[nodiscard]] LoadPeerAgentMsg decode_load_peer_agent(std::span<const std::uint8_t> payload);
[[nodiscard]] TransferBatchMsg decode_transfer_batch(std::span<const std::uint8_t> payload);
[[nodiscard]] TransferBatchAckMsg decode_transfer_batch_ack(std::span<const std::uint8_t> payload);

}  // namespace laoyao::infer::wire
