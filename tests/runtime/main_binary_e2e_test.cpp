#include "../scheduler/check.h"
#include "config/server_args.h"
#include "engine/worker_channel/ipc_worker_channel.h"
#include "request_service.grpc.pb.h"

#include <arpa/inet.h>
#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace laoyao::infer;

namespace {

int parse_key_int(std::string_view line, std::string_view key) {
    const auto pos = line.find(key);
    CHECK(pos != std::string_view::npos);
    const auto start = pos + key.size();
    std::size_t end = start;
    while (end < line.size() && line[end] >= '0' && line[end] <= '9') ++end;
    CHECK(end > start);
    return std::stoi(std::string(line.substr(start, end - start)));
}

std::string http_get(int port, std::string_view path) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<std::uint16_t>(port));
    CHECK(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    CHECK(::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);

    const std::string req = "GET " + std::string(path) + " HTTP/1.1\r\nHost: localhost\r\n\r\n";
    CHECK(::send(fd, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size()));
    std::string raw;
    char buf[1024];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    return raw;
}

TokenId run_grpc_prefill(int grpc_port, const std::string& req_id, const std::vector<TokenId>& prompt) {
    namespace wire = laoyao::infer::v1;
    auto stub = wire::RequestService::NewStub(
        grpc::CreateChannel("127.0.0.1:" + std::to_string(grpc_port), grpc::InsecureChannelCredentials()));
    grpc::ClientContext ctx;
    auto stream = stub->Run(&ctx);

    wire::RequestCommand cmd;
    auto* submit = cmd.mutable_submit();
    submit->set_request_id(req_id);
    for (TokenId tok : prompt) submit->add_prompt_token_ids(tok);
    submit->set_max_new_tokens(4);
    submit->set_entry_stage(wire::STAGE_PREFILL);
    CHECK(stream->Write(cmd));

    TokenId first_token = -1;
    bool got_handoff = false;
    wire::RequestEvent ev;
    while (stream->Read(&ev)) {
        CHECK(ev.request_id() == req_id);
        if (ev.new_token_ids_size() > 0) first_token = ev.new_token_ids(0);
        if (ev.has_handoff_complete()) got_handoff = true;
    }
    CHECK(stream->Finish().ok());
    CHECK(got_handoff && first_token >= 0);
    return first_token;
}

void build_worker_launch_config_translates_server_args() {
    ServerArgs empty;
    bool threw = false;
    try {
        (void)build_worker_launch_config(empty);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    ServerArgs args;
    args.parallel = {.tp_size = 2, .dp_size = 2, .ep_size = 2};
    args.scheduler.max_batch_size = 32;
    args.engine.model_path = "/models/llama";
    args.engine.page_size = 8;
    args.engine.gpu_memory_utilization = 0.75;
    args.engine.max_model_len = 2048;
    args.engine.max_blocks = 64;
    args.engine.dtype = "bfloat16";
    args.engine.master_port = 29601;

    const auto cfg = build_worker_launch_config(args);
    CHECK(cfg.topology.world_size() == 4 && cfg.topology.dp_size() == 2 && cfg.topology.args().tp_size == 2);
    CHECK(cfg.handshake_timeout_ms == 600000 && cfg.shutdown_timeout_ms == 20000);
    CHECK(cfg.command == (std::vector<std::string>{
                             "python3", "-m", "laoyao_infer.worker.worker_main", "--model-path", "/models/llama",
                             "--page-size", "8", "--gpu-memory-utilization", "0.7500", "--max-reqs", "32",
                             "--role", "prefill", "--max-model-len", "2048", "--max-blocks", "64",
                             "--linear-state-memory-fraction", "0.2500", "--dtype", "bfloat16"}));
    CHECK(cfg.env == (std::vector<std::pair<std::string, std::string>>{
                         {"PYTHONDONTWRITEBYTECODE", "1"},
                         {"MASTER_ADDR", "127.0.0.1"},
                         {"MASTER_PORT", "29601"}}));
}

// 真实拉起编译产物 laoyao-infer 二进制（DP=2×TP=2×EP=2，4 个子进程 Worker），验证启动握手、gRPC 推理、HTTP 监控与 SIGTERM 优雅停机。
void main_binary_runs_full_dp2_ep2_engine_grpc_http_and_graceful_shutdown(const std::string& binary_path,
                                                                          const std::string& python_path) {
    int pipe_fds[2]{-1, -1};
    CHECK(::pipe(pipe_fds) == 0);

    const pid_t pid = ::fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        ::close(pipe_fds[0]);
        ::dup2(pipe_fds[1], STDERR_FILENO);
        ::close(pipe_fds[1]);
        ::setenv("FAKE_WORKER_MODE", "dp2_dram", 1);
        ::setenv("LAOYAO_WORKER_MODULE", "fake_worker", 1);
        ::setenv("PYTHONPATH", python_path.c_str(), 1);
        std::vector<std::string> argv_storage{
            binary_path,
            "--listen",
            "127.0.0.1:0",
            "--monitor_address",
            "127.0.0.1:0",
            "--role",
            "prefill",
            "--tp_size",
            "2",
            "--dp_size",
            "2",
            "--ep_size",
            "2",
            "--model_path",
            "/fake/model",
            "--page_size",
            "4",
        };
        std::vector<char*> argv;
        for (auto& s : argv_storage) argv.push_back(s.data());
        argv.push_back(nullptr);
        ::execv(binary_path.c_str(), argv.data());
        ::_exit(127);
    }
    ::close(pipe_fds[1]);

    // 从 laoyao-infer stderr 读取就绪行，解析操作系统分配的 gRPC 端口与 Monitor HTTP 端口。
    std::string log_buf;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    std::size_t ready_pos = std::string::npos;
    while (true) {
        ready_pos = log_buf.find("laoyao-infer ready:");
        if (ready_pos != std::string::npos && log_buf.find('\n', ready_pos) != std::string::npos) break;
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
        CHECK(rem.count() > 0);
        pollfd pfd{.fd = pipe_fds[0], .events = POLLIN, .revents = 0};
        const int r = ::poll(&pfd, 1, static_cast<int>(rem.count()));
        CHECK(r > 0);
        char buf[512];
        const ssize_t n = ::read(pipe_fds[0], buf, sizeof(buf));
        CHECK(n > 0);
        log_buf.append(buf, static_cast<std::size_t>(n));
    }
    ::close(pipe_fds[0]);

    const std::string_view ready_line = std::string_view(log_buf).substr(ready_pos);
    const int grpc_port = parse_key_int(ready_line, "(port=");
    const int monitor_port = parse_key_int(ready_line, "monitor_port=");
    CHECK(grpc_port > 0 && monitor_port > 0);

    // 验证 HTTP /health 与 /load（双 DP HBM 12/18 页 + 整机共享 DRAM 64 页）。
    CHECK(http_get(monitor_port, "/health").find("200 OK") != std::string::npos);
    const auto load = http_get(monitor_port, "/load");
    CHECK(load.find("\"dram_total_pages\":64") != std::string::npos);
    CHECK(load.find("\"hbm_total_pages\":12") != std::string::npos);
    CHECK(load.find("\"hbm_total_pages\":18") != std::string::npos);

    // 真实 gRPC 推理：同前缀两条走 DP 0（token=10）并命中前缀，第 3 条新前缀走 DP 1（token=110）。
    CHECK(run_grpc_prefill(grpc_port, "bin-r1", {1, 2, 3, 4}) == 10);
    CHECK(run_grpc_prefill(grpc_port, "bin-r2", {1, 2, 3, 4}) == 10);
    CHECK(run_grpc_prefill(grpc_port, "bin-r3", {9, 10, 11, 12}) == 110);

    std::string metrics;
    const auto metrics_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < metrics_deadline) {
        metrics = http_get(monitor_port, "/metrics");
        if (metrics.find("laoyao_requests_finished_total 3\n") != std::string::npos) break;
        ::usleep(5000);
    }
    CHECK(metrics.find("laoyao_requests_finished_total 3\n") != std::string::npos);
    CHECK(metrics.find("laoyao_prefix_hit_tokens_total 4\n") != std::string::npos);

    // SIGTERM 触发 SignalWatcher 优雅停机并回收全部 4 个 Python 子进程，主进程干净返回 0。
    CHECK(::kill(pid, SIGTERM) == 0);
    int status = 0;
    CHECK(::waitpid(pid, &status, 0) == pid);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 3);
    build_worker_launch_config_translates_server_args();
    main_binary_runs_full_dp2_ep2_engine_grpc_http_and_graceful_shutdown(argv[1], argv[2]);
    return 0;
}
