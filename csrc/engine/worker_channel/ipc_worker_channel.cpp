#include "engine/worker_channel/ipc_worker_channel.h"

#include "config/server_args.h"
#include "engine/worker_channel/shared_memory_region.h"
#include "engine/worker_channel/wire_codec.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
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

using SteadyClock = std::chrono::steady_clock;

void set_cloexec(int fd) {
    const int flags = fcntl(fd, F_GETFD);
    if (flags >= 0) (void)fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
}

void set_nonblock(int fd) {
    const int flags = fcntl(fd, F_GETFL);
    if (flags >= 0) (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

void disable_sigpipe(int fd) {
#ifdef SO_NOSIGPIPE
    const int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
    (void)fd;
#endif
}

bool send_all(int fd, std::span<const std::uint8_t> data) {
    std::size_t sent = 0;
#ifdef MSG_NOSIGNAL
    constexpr int kFlags = MSG_NOSIGNAL;
#else
    constexpr int kFlags = 0;
#endif
    while (sent < data.size()) {
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, kFlags);
        if (n > 0) {
            sent += static_cast<std::size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        return false;
    }
    return true;
}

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

enum class RecvStatus { Ok, Stopped, Timeout, Eof, Error };

RecvStatus recv_exact(int fd, std::uint8_t* dst, std::size_t len, int stop_fd,
                      std::optional<SteadyClock::time_point> deadline) {
    std::size_t got = 0;
    while (got < len) {
        int timeout_ms = -1;
        if (deadline) {
            const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(*deadline - SteadyClock::now());
            if (rem.count() <= 0) return RecvStatus::Timeout;
            timeout_ms = static_cast<int>(rem.count());
        }

        pollfd pfds[2]{};
        nfds_t nfds = 0;
        if (stop_fd >= 0) pfds[nfds++] = {.fd = stop_fd, .events = POLLIN, .revents = 0};
        const nfds_t fd_idx = nfds;
        pfds[nfds++] = {.fd = fd, .events = POLLIN, .revents = 0};

        const int ready = ::poll(pfds, nfds, timeout_ms);
        if (ready < 0) {
            if (errno == EINTR) continue;
            return RecvStatus::Error;
        }
        if (ready == 0) return RecvStatus::Timeout;
        if (stop_fd >= 0 && (pfds[0].revents & (POLLIN | POLLHUP | POLLERR))) return RecvStatus::Stopped;
        if (pfds[fd_idx].revents & (POLLERR | POLLNVAL)) return RecvStatus::Error;

        const ssize_t n = ::recv(fd, dst + got, len - got, 0);
        if (n > 0) {
            got += static_cast<std::size_t>(n);
            continue;
        }
        if (n == 0) return RecvStatus::Eof;
        if (errno == EINTR) continue;
        return RecvStatus::Error;
    }
    return RecvStatus::Ok;
}

RecvStatus recv_frame(int fd, int stop_fd, std::optional<SteadyClock::time_point> deadline, wire::MsgType& out_type,
                      std::vector<std::uint8_t>& out_payload) {
    std::uint8_t hdr[wire::kFrameHeaderBytes]{};
    const auto hdr_status = recv_exact(fd, hdr, wire::kFrameHeaderBytes, stop_fd, deadline);
    if (hdr_status != RecvStatus::Ok) return hdr_status;

    const std::uint32_t payload_len = static_cast<std::uint32_t>(hdr[0]) | (static_cast<std::uint32_t>(hdr[1]) << 8) |
                                      (static_cast<std::uint32_t>(hdr[2]) << 16) |
                                      (static_cast<std::uint32_t>(hdr[3]) << 24);
    if (payload_len > wire::kMaxFramePayloadBytes) return RecvStatus::Error;

    out_type = static_cast<wire::MsgType>(hdr[4]);
    out_payload.resize(payload_len);
    if (payload_len == 0) return RecvStatus::Ok;
    return recv_exact(fd, out_payload.data(), payload_len, stop_fd, deadline);
}

void close_fd(int& fd) {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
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

        const pid_t pid = ::fork();
        if (pid < 0) {
            ::close(fds[0]);
            ::close(fds[1]);
            stop_and_reap_workers();
            throw std::runtime_error("failed to fork worker rank " + std::to_string(r));
        }
        if (pid == 0) {
            sigset_t empty{};
            sigemptyset(&empty);
            ::sigprocmask(SIG_SETMASK, &empty, nullptr);
            ::close(fds[0]);
            const std::string rank_s = std::to_string(r);
            const std::string world_s = std::to_string(world_size);
            const std::string out_s = std::to_string(domain_output_rank);
            const std::string dp_s = std::to_string(pargs.dp_size);
            const std::string dp_rank_s = std::to_string(coord.dp_rank);
            const std::string tp_s = std::to_string(pargs.tp_size);
            const std::string pp_s = std::to_string(pargs.pp_size);
            const std::string cp_s = std::to_string(pargs.cp_size);
            const std::string ep_s = std::to_string(pargs.ep_size);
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
            ::setenv("LAOYAO_IPC_FD", fd_s.c_str(), 1);
            for (const auto& [k, v] : config_.env) ::setenv(k.c_str(), v.c_str(), 1);
            ::execvp(argv[0], argv.data());
            ::_exit(127);
        }
        ::close(fds[1]);
        workers_[r] = {.pid = pid, .fd = fds[0], .reaped = false};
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
                                                         config_.dram_hugepage_bytes));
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

            if (config_.topology.is_output_rank(r)) {
                wire::MsgType type{};
                std::vector<std::uint8_t> payload;
                const auto st = recv_frame(workers_[r].fd, stop_pipe_[0], std::nullopt, type, payload);
                if (st == RecvStatus::Stopped) return;
                if (st != RecvStatus::Ok) {
                    set_error("output rank " + std::to_string(r) + " disconnected: " + describe_worker_exit(r));
                    return;
                }
                if (type != wire::MsgType::ExecOutput) {
                    set_error("unexpected message type from output rank " + std::to_string(r));
                    return;
                }
                try {
                    auto out = wire::decode_worker_output(payload);
                    if (out.rank != r) {
                        set_error("mismatched rank in WorkerOutput from rank " + std::to_string(r));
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
            } else {
                // 非 output_rank 热路径不应发送数据，可读或 HUP 即表示进程退出或协议异常。
                std::uint8_t probe = 0;
                const ssize_t n = ::recv(workers_[r].fd, &probe, 1, MSG_DONTWAIT);
                if (n > 0) {
                    set_error("unexpected message from non-output rank " + std::to_string(r));
                } else {
                    set_error("worker rank " + std::to_string(r) + " disconnected: " + describe_worker_exit(r));
                }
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
    };
    if (e.max_model_len > 0) {
        cfg.command.push_back("--max-model-len");
        cfg.command.push_back(std::to_string(e.max_model_len));
    }
    if (e.max_blocks > 0) {
        cfg.command.push_back("--max-blocks");
        cfg.command.push_back(std::to_string(e.max_blocks));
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
    if (!e.dtype.empty()) {
        cfg.command.push_back("--dtype");
        cfg.command.push_back(e.dtype);
    }
    cfg.env = {
        {"PYTHONDONTWRITEBYTECODE", "1"},
        {"MASTER_ADDR", e.master_addr},
        {"MASTER_PORT", std::to_string(e.master_port)},
    };
    cfg.dram_hugepage_bytes = static_cast<std::size_t>(e.dram_kv_hugepage_size);
    cfg.handshake_timeout_ms = e.handshake_timeout_ms;
    cfg.shutdown_timeout_ms = e.shutdown_timeout_ms;
    return cfg;
}

}  // namespace laoyao::infer
