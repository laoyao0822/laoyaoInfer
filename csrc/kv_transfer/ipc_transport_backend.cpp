#include "kv_transfer/ipc_transport_backend.h"

#include "engine/worker_channel/ipc_socket.h"
#include "engine/worker_channel/wire_codec.h"

#include <cerrno>
#include <map>
#include <poll.h>
#include <stdexcept>
#include <unistd.h>
#include <utility>

namespace laoyao::infer {
namespace {

wire::TransferBatchMsg to_wire_batch(std::uint64_t sub_id, TransferDirection dir, const std::string& remote_agent,
                                     std::span<const RemoteCopyOp> ops) {
    const bool is_read = (dir == TransferDirection::RdmaRead);
    wire::TransferBatchMsg msg{.sub_batch_id = sub_id, .is_write = !is_read, .remote_agent = remote_agent};
    msg.ops.reserve(ops.size());
    for (const auto& op : ops) {
        msg.ops.push_back(wire::TransferSliceOp{
            .local_addr = is_read ? op.dst_base_addr + op.dst_offset : op.src_base_addr + op.src_offset,
            .remote_addr = is_read ? op.src_base_addr + op.src_offset : op.dst_base_addr + op.dst_offset,
            .num_bytes = op.num_bytes,
            .local_device_id = is_read ? op.dst_device_id : op.src_device_id,
            .remote_device_id = is_read ? op.src_device_id : op.dst_device_id,
            .local_tier = is_read ? op.dst_tier : op.src_tier,
            .remote_tier = is_read ? op.src_tier : op.dst_tier,
        });
    }
    return msg;
}

}  // namespace

IpcTransportBackend::IpcTransportBackend(std::vector<int> rank_fds)
    : rank_fds_(std::move(rank_fds)), loaded_agents_by_rank_(rank_fds_.size()) {
    if (rank_fds_.empty()) throw std::invalid_argument("IpcTransportBackend requires at least one rank transfer fd");
    for (const int fd : rank_fds_) {
        if (fd < 0) throw std::invalid_argument("IpcTransportBackend received invalid transfer fd");
    }
    if (::pipe(stop_pipe_) != 0) throw std::runtime_error("IpcTransportBackend failed to create stop pipe");
    ipc::set_cloexec(stop_pipe_[0]);
    ipc::set_cloexec(stop_pipe_[1]);
    ipc::set_nonblock(stop_pipe_[0]);
    ipc::set_nonblock(stop_pipe_[1]);
    reader_thread_ = std::thread(&IpcTransportBackend::reader_loop, this);
}

IpcTransportBackend::~IpcTransportBackend() { shutdown(); }

void IpcTransportBackend::set_wakeup(std::function<void()> wakeup) {
    std::lock_guard lock(mutex_);
    wakeup_ = std::move(wakeup);
}

void IpcTransportBackend::register_peer_agents(std::span<const AgentMetadata> agents) {
    std::lock_guard lock(mutex_);
    for (const auto& a : agents) {
        if (!a.agent_name.empty() && !a.metadata.empty()) {
            peer_agents_[a.agent_name] = a.metadata;
        }
    }
}

std::uint64_t IpcTransportBackend::submit_batch(std::span<const RemoteCopyOp> ops) {
    std::function<void()> wake;
    std::uint64_t batch_id = 0;
    {
        std::lock_guard lock(mutex_);
        batch_id = next_batch_id_++;
        if (ops.empty()) {
            completed_.push_back({batch_id, true, {}});
            wake = wakeup_;
        } else if (shutdown_) {
            completed_.push_back({batch_id, false, "IpcTransportBackend shut down"});
            wake = wakeup_;
        } else {
            // 按 (本地执行 rank, 对端 agent_name, 传输方向) 拆分子批次并发派发给各 Worker 传输线程。
            using GroupKey = std::tuple<std::size_t, std::string, TransferDirection>;
            std::map<GroupKey, std::vector<RemoteCopyOp>> grouped;
            for (const auto& op : ops) {
                const bool is_read = (op.direction == TransferDirection::RdmaRead);
                const std::size_t local_rank = is_read ? op.dst_rank : op.src_rank;
                const std::string& remote_agent = is_read ? op.src_endpoint : op.dst_endpoint;
                if (local_rank >= rank_fds_.size()) {
                    completed_.push_back({batch_id, false, "local rank out of range in RemoteCopyOp"});
                    wake = wakeup_;
                    grouped.clear();
                    break;
                }
                grouped[{local_rank, remote_agent, op.direction}].push_back(op);
            }

            if (!grouped.empty()) {
                std::vector<std::pair<std::size_t, std::vector<std::uint8_t>>> frames_to_send;
                std::vector<std::pair<std::uint64_t, std::size_t>> created_subs;
                std::string prep_err;

                for (const auto& [key, group_ops] : grouped) {
                    const auto& [local_rank, remote_agent, dir] = key;
                    if (!loaded_agents_by_rank_[local_rank].contains(remote_agent)) {
                        const auto mit = peer_agents_.find(remote_agent);
                        if (mit == peer_agents_.end()) {
                            prep_err = "missing agent_metadata for remote agent: " + remote_agent;
                            break;
                        }
                        frames_to_send.emplace_back(
                            local_rank, wire::encode_load_peer_agent({remote_agent, mit->second}));
                        loaded_agents_by_rank_[local_rank].insert(remote_agent);
                    }
                    const auto sub_id = next_sub_id_++;
                    frames_to_send.emplace_back(
                        local_rank, wire::encode_transfer_batch(to_wire_batch(sub_id, dir, remote_agent, group_ops)));
                    created_subs.emplace_back(sub_id, local_rank);
                }

                if (!prep_err.empty()) {
                    completed_.push_back({batch_id, false, std::move(prep_err)});
                    wake = wakeup_;
                } else {
                    parent_batches_[batch_id] = ParentBatch{.remaining = created_subs.size(), .ok = true};
                    for (const auto& [sub_id, r] : created_subs) sub_to_parent_[sub_id] = {batch_id, r};

                    for (const auto& [rank, frame] : frames_to_send) {
                        if (!ipc::send_all(rank_fds_[rank], frame)) {
                            parent_batches_.erase(batch_id);
                            for (const auto& [sub_id, _] : created_subs) sub_to_parent_.erase(sub_id);
                            completed_.push_back({batch_id, false, "failed to send transfer batch to worker rank"});
                            wake = wakeup_;
                            break;
                        }
                    }
                }
            }
        }
    }
    if (wake) wake();
    return batch_id;
}

std::vector<TransferBatchCompletion> IpcTransportBackend::poll_completed() {
    std::lock_guard lock(mutex_);
    return std::exchange(completed_, {});
}

void IpcTransportBackend::complete_sub_batch(std::uint64_t sub_id, bool ok, std::string error) {
    std::function<void()> wake;
    {
        std::lock_guard lock(mutex_);
        const auto sit = sub_to_parent_.find(sub_id);
        if (sit == sub_to_parent_.end()) return;
        const auto batch_id = sit->second.first;
        sub_to_parent_.erase(sit);

        const auto pit = parent_batches_.find(batch_id);
        if (pit == parent_batches_.end()) return;
        if (!ok && pit->second.ok) {
            pit->second.ok = false;
            pit->second.error = std::move(error);
        }
        if (--pit->second.remaining == 0) {
            completed_.push_back({batch_id, pit->second.ok, std::move(pit->second.error)});
            parent_batches_.erase(pit);
            wake = wakeup_;
        }
    }
    if (wake) wake();
}

void IpcTransportBackend::fail_rank_batches(std::size_t rank, const std::string& reason) {
    std::vector<std::uint64_t> affected;
    {
        std::lock_guard lock(mutex_);
        for (const auto& [sub_id, info] : sub_to_parent_) {
            if (info.second == rank) affected.push_back(sub_id);
        }
    }
    for (const auto sub_id : affected) complete_sub_batch(sub_id, false, reason);
}

void IpcTransportBackend::reader_loop() {
    const auto n = rank_fds_.size();
    std::vector<bool> alive(n, true);
    std::vector<pollfd> pfds;
    std::vector<std::size_t> rank_map;

    while (true) {
        pfds.clear();
        rank_map.clear();
        pfds.push_back({.fd = stop_pipe_[0], .events = POLLIN, .revents = 0});
        for (std::size_t r = 0; r < n; ++r) {
            if (alive[r] && rank_fds_[r] >= 0) {
                pfds.push_back({.fd = rank_fds_[r], .events = POLLIN, .revents = 0});
                rank_map.push_back(r);
            }
        }
        if (rank_map.empty()) return;

        const int ready = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), -1);
        if (ready < 0) {
            if (errno == EINTR) continue;
            return;
        }
        if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) return;

        for (std::size_t i = 0; i < rank_map.size(); ++i) {
            if (pfds[i + 1].revents == 0) continue;
            const auto r = rank_map[i];
            wire::MsgType type{};
            std::vector<std::uint8_t> payload;
            const auto st = ipc::recv_frame(rank_fds_[r], stop_pipe_[0], std::nullopt, type, payload);
            if (st == ipc::RecvStatus::Stopped) return;
            if (st != ipc::RecvStatus::Ok) {
                alive[r] = false;
                fail_rank_batches(r, "worker transfer socket disconnected");
                continue;
            }
            if (type != wire::MsgType::TransferBatchAck) {
                alive[r] = false;
                fail_rank_batches(r, "unexpected transfer message type from worker");
                continue;
            }
            try {
                auto ack = wire::decode_transfer_batch_ack(payload);
                complete_sub_batch(ack.sub_batch_id, ack.ok, std::move(ack.error));
            } catch (const std::exception& err) {
                alive[r] = false;
                fail_rank_batches(r, std::string("malformed TransferBatchAck: ") + err.what());
            }
        }
    }
}

void IpcTransportBackend::shutdown() {
    int stop_w = -1;
    {
        std::lock_guard lock(mutex_);
        if (shutdown_) return;
        shutdown_ = true;
        stop_w = stop_pipe_[1];
    }
    const auto bye = wire::encode_shutdown();
    for (int fd : rank_fds_) {
        if (fd >= 0) (void)ipc::send_all(fd, bye);
    }
    if (stop_w >= 0) {
        const std::uint8_t b = 1;
        (void)::write(stop_w, &b, 1);
    }
    if (reader_thread_.joinable()) reader_thread_.join();
    for (int& fd : rank_fds_) ipc::close_fd(fd);
    ipc::close_fd(stop_pipe_[0]);
    ipc::close_fd(stop_pipe_[1]);
}

}  // namespace laoyao::infer
