#include "engine/worker_channel/ipc_socket.h"

#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace laoyao::infer::ipc {
namespace {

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

}  // namespace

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

void close_fd(int& fd) {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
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

}  // namespace laoyao::infer::ipc
