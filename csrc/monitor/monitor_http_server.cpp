#include "monitor/monitor_http_server.h"

#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <iomanip>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sstream>
#include <string_view>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

namespace laoyao::infer {
namespace {

constexpr std::size_t kMaxHttpRequestBytes = 4096;
constexpr int kClientTimeoutMs = 200;

void close_fd(int& fd) {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

void set_cloexec(int fd) {
    const int flags = ::fcntl(fd, F_GETFD);
    if (flags >= 0) (void)::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
}

void set_nonblock(int fd) {
    const int flags = ::fcntl(fd, F_GETFL);
    if (flags >= 0) (void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

void disable_sigpipe(int fd) {
#ifdef SO_NOSIGPIPE
    const int one = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
    (void)fd;
#endif
}

bool parse_host_port(const std::string& address, std::string& host, std::string& port) {
    const auto colon = address.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= address.size()) return false;
    host = address.substr(0, colon);
    port = address.substr(colon + 1);
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') {
        host = host.substr(1, host.size() - 2);
    }
    return !host.empty() && !port.empty();
}

void send_all(int fd, std::string_view data) {
#ifdef MSG_NOSIGNAL
    constexpr int kFlags = MSG_NOSIGNAL;
#else
    constexpr int kFlags = 0;
#endif
    std::size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, kFlags);
        if (n > 0) {
            sent += static_cast<std::size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        return;
    }
}

std::string make_http_response(int status_code, std::string_view reason, std::string_view content_type,
                               std::string_view body, std::string_view extra_header = {}) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << ' ' << reason << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n";
    if (!extra_header.empty()) oss << extra_header << "\r\n";
    oss << "Connection: close\r\n\r\n" << body;
    return oss.str();
}

}  // namespace

MonitorHttpServer::MonitorHttpServer(const InstanceMonitor& monitor) : monitor_(monitor) {}

MonitorHttpServer::~MonitorHttpServer() { stop(); }

bool MonitorHttpServer::start(const std::string& listen_address, int* bound_port) {
    if (bound_port) *bound_port = 0;
    if (running()) return false;
    std::string host;
    std::string port_str;
    if (!parse_host_port(listen_address, host, port_str)) return false;

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* res = nullptr;
    if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) return false;

    int fd = -1;
    for (auto* p = res; p != nullptr; p = p->ai_next) {
        fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        const int one = 1;
        (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(fd, p->ai_addr, p->ai_addrlen) == 0 && ::listen(fd, 64) == 0) break;
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    if (fd < 0) return false;

    set_cloexec(fd);
    set_nonblock(fd);

    sockaddr_storage ss{};
    socklen_t slen = sizeof(ss);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&ss), &slen) != 0) {
        ::close(fd);
        return false;
    }
    if (ss.ss_family == AF_INET) {
        bound_port_ = ntohs(reinterpret_cast<const sockaddr_in*>(&ss)->sin_port);
    } else if (ss.ss_family == AF_INET6) {
        bound_port_ = ntohs(reinterpret_cast<const sockaddr_in6*>(&ss)->sin6_port);
    } else {
        ::close(fd);
        return false;
    }

    if (::pipe(stop_pipe_) != 0) {
        ::close(fd);
        return false;
    }
    set_cloexec(stop_pipe_[0]);
    set_cloexec(stop_pipe_[1]);
    set_nonblock(stop_pipe_[0]);
    set_nonblock(stop_pipe_[1]);

    listen_fd_ = fd;
    running_.store(true, std::memory_order_release);
    thread_ = std::thread(&MonitorHttpServer::serve_loop, this);
    if (bound_port) *bound_port = bound_port_;
    return true;
}

void MonitorHttpServer::stop() {
    running_.store(false, std::memory_order_release);
    if (stop_pipe_[1] >= 0) {
        const std::uint8_t byte = 1;
        (void)::write(stop_pipe_[1], &byte, 1);
    }
    if (thread_.joinable()) thread_.join();
    close_fd(listen_fd_);
    close_fd(stop_pipe_[0]);
    close_fd(stop_pipe_[1]);
    bound_port_ = 0;
}

void MonitorHttpServer::serve_loop() {
    while (running_.load(std::memory_order_acquire)) {
        pollfd pfds[2]{
            {.fd = stop_pipe_[0], .events = POLLIN, .revents = 0},
            {.fd = listen_fd_, .events = POLLIN, .revents = 0},
        };
        const int ready = ::poll(pfds, 2, -1);
        if (ready < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) break;
        if (!(pfds[1].revents & POLLIN)) continue;

        while (running_.load(std::memory_order_acquire)) {
            const int client_fd = ::accept(listen_fd_, nullptr, nullptr);
            if (client_fd < 0) {
                if (errno == EINTR) continue;
                break;
            }
            handle_client(client_fd);
            ::close(client_fd);
        }
    }
}

void MonitorHttpServer::handle_client(int client_fd) const {
    set_cloexec(client_fd);
    disable_sigpipe(client_fd);
    const timeval tv{.tv_sec = kClientTimeoutMs / 1000, .tv_usec = (kClientTimeoutMs % 1000) * 1000};
    (void)::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    std::string req;
    req.reserve(512);
    char buf[1024];
    while (req.size() < kMaxHttpRequestBytes) {
        const ssize_t n = ::recv(client_fd, buf, std::min(sizeof(buf), kMaxHttpRequestBytes - req.size()), 0);
        if (n > 0) {
            req.append(buf, static_cast<std::size_t>(n));
            if (req.find("\r\n\r\n") != std::string::npos) break;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;
    }

    const auto line_end = req.find("\r\n");
    if (line_end == std::string::npos) return;
    const std::string_view line(req.data(), line_end);
    const auto sp1 = line.find(' ');
    if (sp1 == std::string_view::npos) return;
    const auto sp2 = line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos) return;

    const auto method = line.substr(0, sp1);
    auto path = line.substr(sp1 + 1, sp2 - sp1 - 1);
    if (const auto q = path.find('?'); q != std::string_view::npos) path = path.substr(0, q);

    if (method != "GET") {
        send_all(client_fd,
                 make_http_response(405, "Method Not Allowed", "text/plain", "method not allowed\n", "Allow: GET"));
        return;
    }

    if (path == "/health") {
        const bool ok = monitor_.healthy();
        send_all(client_fd, make_http_response(ok ? 200 : 503, ok ? "OK" : "Service Unavailable", "application/json",
                                               ok ? "{\"healthy\":true}\n" : "{\"healthy\":false}\n"));
        return;
    }

    if (path == "/load") {
        const auto load = monitor_.load_snapshot();
        const auto body = format_load_json(*load);
        send_all(client_fd, make_http_response(200, "OK", "application/json", body));
        return;
    }

    if (path == "/metrics") {
        const auto metrics = monitor_.metrics_snapshot();
        if (!metrics) {
            send_all(client_fd, make_http_response(404, "Not Found", "text/plain", "metrics disabled\n"));
            return;
        }
        const auto load = monitor_.load_snapshot();
        const auto body = format_prometheus_metrics(*load, *metrics);
        send_all(client_fd,
                 make_http_response(200, "OK", "text/plain; version=0.0.4; charset=utf-8", body));
        return;
    }

    send_all(client_fd, make_http_response(404, "Not Found", "text/plain", "not found\n"));
}

std::string MonitorHttpServer::format_load_json(const InstanceLoadSnapshot& load) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "{\"version\":" << load.version
        << ",\"timestamp_us\":" << load.timestamp_us
        << ",\"healthy\":" << (load.healthy ? "true" : "false")
        << ",\"waiting_requests\":" << load.waiting_requests
        << ",\"active_requests\":" << load.active_requests
        << ",\"in_flight_steps\":" << load.in_flight_steps
        << ",\"dram_free_pages\":" << load.dram_free_pages
        << ",\"dram_total_pages\":" << load.dram_total_pages
        << ",\"dram_used_ratio\":" << load.dram_used_ratio()
        << ",\"domains\":[";
    for (std::size_t i = 0; i < load.domains.size(); ++i) {
        const auto& d = load.domains[i];
        if (i > 0) oss << ',';
        oss << "{\"domain_id\":" << d.domain_id
            << ",\"active_requests\":" << d.active_requests
            << ",\"active_tokens\":" << d.active_tokens
            << ",\"hbm_free_pages\":" << d.hbm_free_pages
            << ",\"hbm_total_pages\":" << d.hbm_total_pages
            << ",\"hbm_used_ratio\":" << d.hbm_used_ratio()
            << ",\"ema_step_latency_us\":" << std::setprecision(2) << d.ema_step_latency_us << std::setprecision(4)
            << '}';
    }
    oss << "]}\n";
    return oss.str();
}

std::string MonitorHttpServer::format_prometheus_metrics(const InstanceLoadSnapshot& load,
                                                         const InstanceMetricsSnapshot& m) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);

    auto emit = [&](std::string_view name, std::string_view type, auto value) {
        oss << "# TYPE " << name << ' ' << type << '\n' << name << ' ' << value << '\n';
    };
    auto emit_domain = [&](std::string_view name, auto getter, int precision = 4) {
        oss << "# TYPE " << name << " gauge\n" << std::setprecision(precision);
        for (const auto& d : load.domains) {
            oss << name << "{domain=\"" << d.domain_id << "\"} " << getter(d) << '\n';
        }
        oss << std::setprecision(4);
    };

    emit("laoyao_instance_healthy", "gauge", load.healthy ? 1 : 0);
    emit("laoyao_waiting_requests", "gauge", load.waiting_requests);
    emit("laoyao_active_requests", "gauge", load.active_requests);
    emit("laoyao_in_flight_steps", "gauge", load.in_flight_steps);
    emit("laoyao_dram_free_pages", "gauge", load.dram_free_pages);
    emit("laoyao_dram_total_pages", "gauge", load.dram_total_pages);
    emit_domain("laoyao_domain_active_requests", [](const DomainLoad& d) { return d.active_requests; });
    emit_domain("laoyao_domain_active_tokens", [](const DomainLoad& d) { return d.active_tokens; });
    emit_domain("laoyao_domain_hbm_free_pages", [](const DomainLoad& d) { return d.hbm_free_pages; });
    emit_domain("laoyao_domain_hbm_total_pages", [](const DomainLoad& d) { return d.hbm_total_pages; });
    emit_domain("laoyao_domain_ema_step_latency_us", [](const DomainLoad& d) { return d.ema_step_latency_us; }, 2);

    emit("laoyao_requests_admitted_total", "counter", m.requests_admitted_total);
    emit("laoyao_requests_finished_total", "counter", m.requests_finished_total);
    emit("laoyao_requests_cancelled_total", "counter", m.requests_cancelled_total);
    emit("laoyao_requests_failed_total", "counter", m.requests_failed_total);
    emit("laoyao_prompt_tokens_total", "counter", m.prompt_tokens_total);
    emit("laoyao_generated_tokens_total", "counter", m.generated_tokens_total);
    emit("laoyao_prefix_hit_tokens_total", "counter", m.prefix_hit_tokens_total);
    emit("laoyao_watermark_demote_pages_total", "counter", m.watermark_demote_pages_total);
    emit("laoyao_watermark_drop_pages_total", "counter", m.watermark_drop_pages_total);
    emit("laoyao_dram_promote_pages_total", "counter", m.dram_promote_pages_total);
    emit("laoyao_engine_executed_steps_total", "counter", m.executed_steps_total);
    emit("laoyao_engine_dummy_steps_total", "counter", m.dummy_steps_total);
    emit("laoyao_engine_mtp_accepted_tokens_total", "counter", m.mtp_accepted_tokens_total);
    emit("laoyao_engine_last_step_latency_us", "gauge", m.last_step_latency_us);
    return oss.str();
}

}  // namespace laoyao::infer
