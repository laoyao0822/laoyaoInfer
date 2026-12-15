#include "engine/worker_channel/ipc_worker_channel.h"

#include "config/server_args.h"
#include "engine/planner/cuda_graph_planner.h"
#include "engine/worker_channel/ipc_socket.h"
#include "engine/worker_channel/shared_memory_region.h"
#include "engine/worker_channel/wire_codec.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>

namespace laoyao::infer {
namespace {

using ipc::close_fd;
using ipc::disable_sigpipe;
using ipc::recv_frame;
using ipc::RecvStatus;
using ipc::send_all;
using ipc::set_cloexec;
using ipc::set_nonblock;
using ipc::SteadyClock;

bool send_frame_with_fds(int sock_fd, std::span<const std::uint8_t> data, std::span<const int> fds) {
    if (fds.empty()) return send_all(sock_fd, data);
    if (data.empty()) return false;
#ifdef MSG_NOSIGNAL
    constexpr int kFlags = MSG_NOSIGNAL;
#else
    constexpr int kFlags = 0;
#endif
    iovec iov{const_cast<std::uint8_t*>(data.data()), data.size()};
    const std::size_t fds_bytes = fds.size() * sizeof(int);
    const std::size_t ctrl_bytes = CMSG_SPACE(fds_bytes);
    std::vector<std::size_t> ctrl((ctrl_bytes + sizeof(std::size_t) - 1) / sizeof(std::size_t), 0);

    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = ctrl.data();
    msg.msg_controllen = static_cast<decltype(msg.msg_controllen)>(ctrl_bytes);

    cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = static_cast<decltype(cmsg->cmsg_len)>(CMSG_LEN(fds_bytes));
    std::memcpy(CMSG_DATA(cmsg), fds.data(), fds_bytes);

    ssize_t sent = -1;
    while (true) {
        sent = ::sendmsg(sock_fd, &msg, kFlags);
        if (sent > 0) break;
        if (sent < 0 && errno == EINTR) continue;
        return false;
    }
    if (static_cast<std::size_t>(sent) < data.size()) {
        return send_all(sock_fd, data.subspan(static_cast<std::size_t>(sent)));
    }
    return true;
}

}  // namespace

IpcWorkerChannel::IpcWorkerChannel(WorkerLaunchConfig config) : config_(std::move(config)) {
    if (config_.command.empty()) throw std::invalid_argument("WorkerLaunchConfig command must not be empty");
    if (config_.handshake_timeout_ms <= 0 || config_.shutdown_timeout_ms <= 0) {
        throw std::invalid_argument("WorkerLaunchConfig timeouts must be positive");
    }
}

IpcWorkerChannel::~IpcWorkerChannel() { shutdown(); }

void IpcWorkerChannel::set_wakeup(WakeupCallback callback) {
    std::lock_guard lock(mutex_);
    wakeup_ = std::move(callback);
}

void IpcWorkerChannel::spawn_workers() {
    if (::pipe(stop_pipe_) != 0) throw std::runtime_error("failed to create IPC stop pipe");
    set_cloexec(stop_pipe_[0]);
    set_cloexec(stop_pipe_[1]);
    set_nonblock(stop_pipe_[0]);
    set_nonblock(stop_pipe_[1]);

    const auto world_size = config_.topology.world_size();
    const auto& pargs = config_.topology.args();
    workers_.assign(world_size, {});

    std::vector<char*> argv;
    argv.reserve(config_.command.size() + 1);
    for (auto& arg : config_.command) argv.push_back(arg.data());
    argv.push_back(nullptr);

    for (std::size_t r = 0; r < world_size; ++r) {
        const auto coord = config_.topology.coord_of(r);
        const auto domain_output_rank = config_.topology.output_rank(coord.dp_rank);
        int fds[2]{-1, -1};
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) {
            stop_and_reap_workers();
            throw std::runtime_error("failed to create socketpair for worker rank " + std::to_string(r));
        }
        set_cloexec(fds[0]);
        disable_sigpipe(fds[0]);

        int xfer_fds[2]{-1, -1};
        if (config_.enable_transfer_channel) {
            if (::socketpair(AF_UNIX, SOCK_STREAM, 0, xfer_fds) != 0) {
                ::close(fds[0]);
                ::close(fds[1]);
                stop_and_reap_workers();
                throw std::runtime_error("failed to create transfer socketpair for worker rank " + std::to_string(r));
            }
            set_cloexec(xfer_fds[0]);
            disable_sigpipe(xfer_fds[0]);
        }

        const pid_t pid = ::fork();
        if (pid < 0) {
            ::close(fds[0]);
            ::close(fds[1]);
            close_fd(xfer_fds[0]);
            close_fd(xfer_fds[1]);
            stop_and_reap_workers();
            throw std::runtime_error("failed to fork worker rank " + std::to_string(r));
        }
        if (pid == 0) {
            sigset_t empty{};
            sigemptyset(&empty);
            ::sigprocmask(SIG_SETMASK, &empty, nullptr);
            ::close(fds[0]);
            if (xfer_fds[0] >= 0) ::close(xfer_fds[0]);
            const std::string rank_s = std::to_string(r);
            const std::string world_s = std::to_string(world_size);
            const std::string out_s = std::to_string(domain_output_rank);
            const std::string dp_s = std::to_string(pargs.dp_size);
            const std::string dp_rank_s = std::to_string(coord.dp_rank);
            const std::string tp_s = std::to_string(pargs.tp_size);
            const std::string pp_s = std::to_string(pargs.pp_size);
            const std::string cp_s = std::to_string(pargs.cp_size);
            const std::string ep_s = std::to_string(pargs.ep_size);
            const std::string kda_tp_s = std::to_string(pargs.resolved_kda_tp_size());
            const std::string fd_s = std::to_string(fds[1]);
            ::setenv("LAOYAO_RANK", rank_s.c_str(), 1);
            ::setenv("LAOYAO_WORLD_SIZE", world_s.c_str(), 1);
            ::setenv("LAOYAO_OUTPUT_RANK", out_s.c_str(), 1);
            ::setenv("LAOYAO_DP_SIZE", dp_s.c_str(), 1);
            ::setenv("LAOYAO_DP_RANK", dp_rank_s.c_str(), 1);
            ::setenv("LAOYAO_TP_SIZE", tp_s.c_str(), 1);
            ::setenv("LAOYAO_PP_SIZE", pp_s.c_str(), 1);
            ::setenv("LAOYAO_CP_SIZE", cp_s.c_str(), 1);
            ::setenv("LAOYAO_EP_SIZE", ep_s.c_str(), 1);
            ::setenv("LAOYAO_KDA_TP_SIZE", kda_tp_s.c_str(), 1);
            ::setenv("LAOYAO_IPC_FD", fd_s.c_str(), 1);
            if (xfer_fds[1] >= 0) {
                const std::string xfer_s = std::to_string(xfer_fds[1]);
                ::setenv("LAOYAO_TRANSFER_FD", xfer_s.c_str(), 1);
            }
            for (const auto& [k, v] : config_.env) ::setenv(k.c_str(), v.c_str(), 1);
            ::execvp(argv[0], argv.data());
            ::_exit(127);
        }
        ::close(fds[1]);
        close_fd(xfer_fds[1]);
        workers_[r] = {.pid = pid, .fd = fds[0], .transfer_fd = xfer_fds[0], .reaped = false};
    }
    spawned_ = true;
}

std::vector<WorkerSpec> IpcWorkerChannel::handshake_probe() {
    if (shutdown_) throw std::logic_error("IpcWorkerChannel has been shut down");
    if (spawned_) throw std::logic_error("handshake_probe already called");

    spawn_workers();

    const auto world_size = workers_.size();
    const auto deadline = SteadyClock::now() + std::chrono::milliseconds(config_.handshake_timeout_ms);
    std::vector<WorkerSpec> specs(world_size);
    std::vector<bool> received(world_size, false);
    std::size_t remaining = world_size;

    try {
        while (remaining > 0) {
            const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - SteadyClock::now());
            if (rem_ms.count() <= 0) throw std::runtime_error("handshake_probe timed out waiting for workers");

            std::vector<pollfd> pfds;
            std::vector<std::size_t> rank_map;
            for (std::size_t r = 0; r < world_size; ++r) {
                if (!received[r]) {
                    pfds.push_back({.fd = workers_[r].fd, .events = POLLIN, .revents = 0});
                    rank_map.push_back(r);
                }
            }
            const int ready = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), static_cast<int>(rem_ms.count()));
            if (ready < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("poll failed during handshake_probe");
            }
            if (ready == 0) throw std::runtime_error("handshake_probe timed out waiting for workers");

            for (std::size_t i = 0; i < pfds.size(); ++i) {
                if (pfds[i].revents == 0) continue;
                const auto r = rank_map[i];
                wire::MsgType type{};
                std::vector<std::uint8_t> payload;
                const auto st = recv_frame(workers_[r].fd, -1, deadline, type, payload);
                if (st != RecvStatus::Ok) {
                    throw std::runtime_error("handshake_probe failed on rank " + std::to_string(r) + ": " +
                                             describe_worker_exit(r));
                }
                if (type != wire::MsgType::HandshakeProbe) {
                    throw std::runtime_error("unexpected message type during handshake_probe");
                }
                specs[r] = wire::decode_worker_spec(payload);
                received[r] = true;
                --remaining;
            }
        }
    } catch (...) {
        stop_and_reap_workers();
        throw;
    }
    return specs;
}

void IpcWorkerChannel::init_kv(std::span<const KVInitPlan> plans,
                               std::span<const SharedRegionSpec> shared_regions) {
    if (shutdown_) throw std::logic_error("IpcWorkerChannel has been shut down");
    if (!spawned_) throw std::logic_error("handshake_probe must succeed before init_kv");
    if (initialized_) throw std::logic_error("init_kv already called");
    if (plans.size() != workers_.size()) throw std::invalid_argument("KVInitPlan count must match world_size");

    const auto world_size = workers_.size();
    const auto deadline = SteadyClock::now() + std::chrono::milliseconds(config_.handshake_timeout_ms);

    try {
        std::vector<SharedMemoryRegion> regions;
        regions.reserve(shared_regions.size());
        for (std::size_t i = 0; i < shared_regions.size(); ++i) {
            if (shared_regions[i].region_id != i) {
                throw std::invalid_argument("SharedRegionSpec region_id must match index");
            }
            regions.push_back(SharedMemoryRegion::create("laoyao_kv_r" + std::to_string(i),
                                                         shared_regions[i].num_bytes,
                                                         config_.dram_hugepage_bytes,
                                                         shared_regions[i].numa_node));
        }

        for (const auto& plan : plans) {
            if (plan.rank >= world_size) throw std::out_of_range("KVInitPlan rank out of range");
            std::vector<int> fds;
            fds.reserve(plan.shm_region_ids.size());
            for (const auto rid : plan.shm_region_ids) {
                if (rid >= regions.size()) throw std::out_of_range("KVInitPlan shm_region_id out of range");
                fds.push_back(regions[rid].fd());
            }
            const auto frame = wire::encode_kv_init_plan(plan);
            if (!send_frame_with_fds(workers_[plan.rank].fd, frame, fds)) {
                throw std::runtime_error("failed to send KVInitPlan to rank " + std::to_string(plan.rank));
            }
        }

        std::vector<bool> acked(world_size, false);
        transfer_metas_.assign(world_size, std::nullopt);
        std::size_t remaining = world_size;
        while (remaining > 0) {
            const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - SteadyClock::now());
            if (rem_ms.count() <= 0) throw std::runtime_error("init_kv timed out waiting for InitAck");

            std::vector<pollfd> pfds;
            std::vector<std::size_t> rank_map;
            for (std::size_t r = 0; r < world_size; ++r) {
                if (!acked[r]) {
                    pfds.push_back({.fd = workers_[r].fd, .events = POLLIN, .revents = 0});
                    rank_map.push_back(r);
                }
            }
            const int ready = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), static_cast<int>(rem_ms.count()));
            if (ready < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("poll failed during init_kv");
            }
            if (ready == 0) throw std::runtime_error("init_kv timed out waiting for InitAck");

            for (std::size_t i = 0; i < pfds.size(); ++i) {
                if (pfds[i].revents == 0) continue;
                const auto r = rank_map[i];
                wire::MsgType type{};
                std::vector<std::uint8_t> payload;
                const auto st = recv_frame(workers_[r].fd, -1, deadline, type, payload);
                if (st != RecvStatus::Ok) {
                    throw std::runtime_error("init_kv failed on rank " + std::to_string(r) + ": " +
                                             describe_worker_exit(r));
                }
                if (type != wire::MsgType::InitAck) throw std::runtime_error("unexpected message type during init_kv");
                const auto ack = wire::decode_init_ack(payload);
                if (!ack.ok) {
                    throw std::runtime_error("worker rank " + std::to_string(r) + " init_kv error: " + ack.error);
                }
                transfer_metas_[r] = ack.transfer_meta;
                acked[r] = true;
                --remaining;
            }
        }
    } catch (...) {
        stop_and_reap_workers();
        throw;
    }

    initialized_ = true;
    monitor_thread_ = std::thread(&IpcWorkerChannel::monitor_loop, this);
}

void IpcWorkerChannel::dispatch(std::span<const ExecutionPlan> plans) {
    {
        std::lock_guard lock(mutex_);
        if (shutdown_) throw std::logic_error("IpcWorkerChannel has been shut down");
        if (!initialized_) throw std::logic_error("IpcWorkerChannel must complete init_kv before dispatch");
        if (error_) throw std::runtime_error(*error_);
    }

    for (const auto& plan : plans) {
        if (plan.rank >= workers_.size()) throw std::out_of_range("ExecutionPlan rank out of range");
        const auto frame = wire::encode_execution_plan(plan);
        if (!send_all(workers_[plan.rank].fd, frame)) {
            const auto msg = "dispatch failed on rank " + std::to_string(plan.rank) + ": " +
                             describe_worker_exit(plan.rank);
            set_error(msg);
            throw std::runtime_error(msg);
        }
    }
}

std::optional<WorkerOutput> IpcWorkerChannel::try_recv_output() {
    std::lock_guard lock(mutex_);
    if (outputs_.empty()) return std::nullopt;
    auto out = std::move(outputs_.front());
    outputs_.pop_front();
    return out;
}

std::optional<std::string> IpcWorkerChannel::worker_error() const {
    std::lock_guard lock(mutex_);
    return error_;
}

std::vector<int> IpcWorkerChannel::take_transfer_fds() {
    std::lock_guard lock(mutex_);
    if (!config_.enable_transfer_channel) return {};
    std::vector<int> fds;
    fds.reserve(workers_.size());
    for (auto& w : workers_) {
        fds.push_back(w.transfer_fd);
        w.transfer_fd = -1;
    }
    return fds;
}

std::vector<pid_t> IpcWorkerChannel::worker_pids() const {
    std::lock_guard lock(mutex_);
    std::vector<pid_t> pids;
    pids.reserve(workers_.size());
    for (const auto& w : workers_) pids.push_back(w.pid);
    return pids;
}

void IpcWorkerChannel::shutdown() {
    int stop_write = -1;
    {
        std::lock_guard lock(mutex_);
        if (shutdown_) return;
        shutdown_ = true;
        stop_write = stop_pipe_[1];
    }
    if (stop_write >= 0) {
        const std::uint8_t byte = 1;
        (void)::write(stop_write, &byte, 1);
    }
    if (monitor_thread_.joinable()) monitor_thread_.join();
    stop_and_reap_workers();
}

void IpcWorkerChannel::monitor_loop() {
    const auto world_size = workers_.size();
    std::vector<pollfd> pfds(world_size + 1);

    while (true) {
        pfds[0] = {.fd = stop_pipe_[0], .events = POLLIN, .revents = 0};
        for (std::size_t r = 0; r < world_size; ++r) {
            pfds[r + 1] = {.fd = workers_[r].fd, .events = POLLIN, .revents = 0};
        }

        const int ready = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), -1);
        if (ready < 0) {
            if (errno == EINTR) continue;
            set_error("poll error in IpcWorkerChannel monitor thread");
            return;
        }
        if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) return;

        for (std::size_t r = 0; r < world_size; ++r) {
            const short revents = pfds[r + 1].revents;
            if (revents == 0) continue;

            wire::MsgType type{};
            std::vector<std::uint8_t> payload;
            const auto st = recv_frame(workers_[r].fd, stop_pipe_[0], std::nullopt, type, payload);
            if (st == RecvStatus::Stopped) return;
            if (st != RecvStatus::Ok) {
                set_error("worker rank " + std::to_string(r) + " disconnected: " + describe_worker_exit(r));
                return;
            }
            if (type != wire::MsgType::ExecOutput) {
                set_error("unexpected message type from worker rank " + std::to_string(r));
                return;
            }
            try {
                auto out = wire::decode_worker_output(payload);
                if (out.rank != r) {
                    set_error("mismatched rank in WorkerOutput from rank " + std::to_string(r));
                    return;
                }
                if (out.step_id.has_value() && !config_.topology.is_output_rank(r)) {
                    set_error("unexpected step WorkerOutput from non-output rank " + std::to_string(r));
                    return;
                }
                if (!out.step_id.has_value() && (!out.items.empty() || out.completed_transfers.empty())) {
                    set_error("invalid transfer-only WorkerOutput from rank " + std::to_string(r));
                    return;
                }
                WakeupCallback cb;
                {
                    std::lock_guard lock(mutex_);
                    outputs_.push_back(std::move(out));
                    cb = wakeup_;
                }
                if (cb) cb();
            } catch (const std::exception& err) {
                set_error(std::string("failed to decode WorkerOutput: ") + err.what());
                return;
            }
        }
    }
}

void IpcWorkerChannel::set_error(std::string message) {
    WakeupCallback cb;
    {
        std::lock_guard lock(mutex_);
        if (!error_) error_ = std::move(message);
        cb = wakeup_;
    }
    if (cb) cb();
}

std::string IpcWorkerChannel::describe_worker_exit(std::size_t rank) {
    pid_t pid = -1;
    {
        std::lock_guard lock(mutex_);
        if (rank >= workers_.size() || workers_[rank].pid <= 0) return "process not running";
        if (workers_[rank].reaped) return "process already exited";
        pid = workers_[rank].pid;
    }

    // 短暂轮询 waitpid，以便拿到刚断连子进程的真实退出码或终止信号。
    for (int attempt = 0; attempt < 10; ++attempt) {
        int status = 0;
        const pid_t w = ::waitpid(pid, &status, WNOHANG);
        if (w == pid) {
            {
                std::lock_guard lock(mutex_);
                workers_[rank].reaped = true;
            }
            if (WIFSIGNALED(status)) return "killed by signal " + std::to_string(WTERMSIG(status));
            if (WIFEXITED(status)) return "exited with code " + std::to_string(WEXITSTATUS(status));
            return "terminated";
        }
        if (w < 0) {
            std::lock_guard lock(mutex_);
            workers_[rank].reaped = true;
            return "process gone";
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return "socket closed";
}

void IpcWorkerChannel::stop_and_reap_workers() {
    const auto shutdown_frame = wire::encode_shutdown();
    for (auto& w : workers_) {
        close_fd(w.transfer_fd);
        if (w.fd >= 0) {
            (void)send_all(w.fd, shutdown_frame);
            close_fd(w.fd);
        }
    }

    auto reap_until = [&](SteadyClock::time_point deadline) {
        while (true) {
            bool any_alive = false;
            for (auto& w : workers_) {
                if (w.pid <= 0 || w.reaped) continue;
                int status = 0;
                const pid_t res = ::waitpid(w.pid, &status, WNOHANG);
                if (res == w.pid || res < 0) {
                    w.reaped = true;
                } else {
                    any_alive = true;
                }
            }
            if (!any_alive || SteadyClock::now() >= deadline) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    };

    // 发生 Worker 崩溃时对等进程可能正卡在通信/算子中，缩短优雅等待宽限以加速回收。
    const bool crashed = worker_error().has_value();
    const int grace_ms = crashed ? std::min(config_.shutdown_timeout_ms, 200) : config_.shutdown_timeout_ms;
    reap_until(SteadyClock::now() + std::chrono::milliseconds(grace_ms));

    for (auto& w : workers_) {
        if (w.pid > 0 && !w.reaped) (void)::kill(w.pid, SIGTERM);
    }
    reap_until(SteadyClock::now() + std::chrono::milliseconds(200));

    for (auto& w : workers_) {
        if (w.pid > 0 && !w.reaped) {
            (void)::kill(w.pid, SIGKILL);
            int status = 0;
            while (::waitpid(w.pid, &status, 0) < 0 && errno == EINTR) {}
            w.reaped = true;
        }
    }

    close_fd(stop_pipe_[0]);
    close_fd(stop_pipe_[1]);
}

WorkerLaunchConfig build_worker_launch_config(const ServerArgs& args) {
    const auto& e = args.engine;
    if (e.model_path.empty()) throw std::invalid_argument("engine.model_path must not be empty");
    validate_engine_args(e);

    std::ostringstream util;
    util << std::fixed << std::setprecision(4) << e.gpu_memory_utilization;

    WorkerLaunchConfig cfg;
    cfg.topology = ParallelTopology(args.parallel);
    cfg.command = {
        e.worker_python,
        "-m",
        e.worker_module,
        "--model-path",
        e.model_path,
        "--page-size",
        std::to_string(e.page_size),
        "--gpu-memory-utilization",
        util.str(),
        "--max-reqs",
        std::to_string(args.scheduler.max_batch_size),
        "--role",
        std::string(role_name(args.role)),
    };
    if (!e.speculative_model_path.empty()) {
        cfg.command.push_back("--speculative-model-path");
        cfg.command.push_back(e.speculative_model_path);
        cfg.command.push_back("--num-speculative-tokens");
        cfg.command.push_back(std::to_string(e.num_speculative_tokens));
        cfg.command.push_back("--speculative-rejection-method");
        cfg.command.push_back(e.speculative_rejection_method);
    }
    if (e.max_model_len > 0) {
        cfg.command.push_back("--max-model-len");
        cfg.command.push_back(std::to_string(e.max_model_len));
    }
    if (e.max_blocks > 0) {
        cfg.command.push_back("--max-blocks");
        cfg.command.push_back(std::to_string(e.max_blocks));
    }
    if (e.linear_state_slots > 0) {
        cfg.command.push_back("--linear-state-slots");
        cfg.command.push_back(std::to_string(e.linear_state_slots));
    } else {
        std::ostringstream lin_frac;
        const double frac = args.kv_manager.kda_checkpoint_interval == 0 ? 0.0 : e.linear_state_memory_fraction;
        lin_frac << std::fixed << std::setprecision(4) << frac;
        cfg.command.push_back("--linear-state-memory-fraction");
        cfg.command.push_back(lin_frac.str());
    }
    if (args.kv_manager.kda_checkpoint_interval == 0 ||
        args.kv_manager.kda_decode_snapshot_mode == DecodeSnapshotMode::Off) {
        cfg.command.push_back("--no-kda-decode-checkpoints");
    }
    if (e.dram_kv_gb > 0.0) {
        std::ostringstream dram_gb;
        dram_gb << std::fixed << std::setprecision(4) << e.dram_kv_gb;
        cfg.command.push_back("--dram-kv-gb");
        cfg.command.push_back(dram_gb.str());
    }
    if (e.dram_kv_blocks > 0) {
        cfg.command.push_back("--dram-kv-blocks");
        cfg.command.push_back(std::to_string(e.dram_kv_blocks));
    }
    if (e.enable_hisparse) {
        cfg.command.push_back("--enable-hisparse");
        std::ostringstream hs_gb;
        hs_gb << std::fixed << std::setprecision(4) << e.hisparse_host_pool_gb;
        cfg.command.push_back("--hisparse-host-pool-gb");
        cfg.command.push_back(hs_gb.str());
        if (e.hisparse_hot_tokens_per_req > 0) {
            cfg.command.push_back("--hisparse-hot-tokens-per-req");
            cfg.command.push_back(std::to_string(e.hisparse_hot_tokens_per_req));
        }
    }
    if (e.enable_cuda_graph) {
        const auto sizes = resolve_decode_capture_sizes(e, args.scheduler.max_batch_size);
        std::ostringstream cg_sizes;
        for (std::size_t i = 0; i < sizes.size(); ++i) {
            if (i > 0) cg_sizes << ',';
            cg_sizes << sizes[i];
        }
        cfg.command.push_back("--enable-cuda-graph");
        cfg.command.push_back("--cuda-graph-capture-sizes");
        cfg.command.push_back(cg_sizes.str());
    }
    if (!e.dtype.empty()) {
        cfg.command.push_back("--dtype");
        cfg.command.push_back(e.dtype);
    }
    if (e.load_format != "auto") {
        cfg.command.push_back("--load-format");
        cfg.command.push_back(e.load_format);
    }
    if (e.kv_cache_dtype != "auto") {
        cfg.command.push_back("--kv-cache-dtype");
        cfg.command.push_back(e.kv_cache_dtype);
    }
    if (e.indexer_kv_dtype != "auto") {
        cfg.command.push_back("--indexer-kv-dtype");
        cfg.command.push_back(e.indexer_kv_dtype);
    }
    if (e.linear_state_dtype != "auto") {
        cfg.command.push_back("--linear-state-dtype");
        cfg.command.push_back(e.linear_state_dtype);
    }
    if (e.draft_kv_cache_dtype != "auto") {
        cfg.command.push_back("--draft-kv-cache-dtype");
        cfg.command.push_back(e.draft_kv_cache_dtype);
    }
    if (e.proj_fp8 != "none") {
        cfg.command.push_back("--proj-fp8");
        cfg.command.push_back(e.proj_fp8);
    }
    if (args.kv_transfer.backend == "nixl") {
        cfg.enable_transfer_channel = true;
        cfg.command.push_back("--kv-transfer-backend");
        cfg.command.push_back(args.kv_transfer.backend);
    } else if (args.kv_transfer.backend == "fake" && args.role == InstanceRole::Decode) {
        cfg.command.push_back("--zero-init-kv");
    }
    cfg.env = {
        {"PYTHONDONTWRITEBYTECODE", "1"},
        {"MASTER_ADDR", e.master_addr},
        {"MASTER_PORT", std::to_string(e.master_port)},
    };
    if (args.kv_transfer.backend == "nixl") {
        const std::string inst =
            !args.kv_transfer.instance_id.empty()
                ? args.kv_transfer.instance_id
                : (std::string(role_name(args.role)) + "-" + std::to_string(::getpid()));
        cfg.env.emplace_back("LAOYAO_KV_TRANSFER_INSTANCE_ID", inst);
    }
    cfg.dram_hugepage_bytes = static_cast<std::size_t>(e.dram_kv_hugepage_size);
    cfg.handshake_timeout_ms = e.handshake_timeout_ms;
    cfg.shutdown_timeout_ms = e.shutdown_timeout_ms;
    return cfg;
}

}  // namespace laoyao::infer
