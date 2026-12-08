#include "../scheduler/check.h"
#include "kv_transfer/transfer_types.h"
#include "request_service.grpc.pb.h"
#include "scheduler/request/request_io/gateway_request.h"

#include <arpa/inet.h>
#include <grpcpp/client_context.h>
#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif

#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace laoyao::infer;
using namespace std::chrono_literals;

namespace {

namespace wire = laoyao::infer::v1;

const std::vector<TokenId> kPromptA{3, 17, 42, 99, 7, 13, 55, 88, 12, 21};       // len=10 (2 full + 2 tail)
const std::vector<TokenId> kPromptB{3, 17, 42, 99, 61, 77};                      // len=6 (shares 4-tok full page)
const std::vector<TokenId> kPromptExact{3, 17, 42, 99, 7, 13, 55, 88};           // len=8 (2 exact full pages)

std::vector<TokenId> parse_csv_tokens(const std::string& csv) {
    std::vector<TokenId> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(static_cast<TokenId>(std::stoi(item)));
    }
    return out;
}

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

bool wait_metrics_contains(int monitor_port, std::string_view needle, std::chrono::milliseconds timeout = 5000ms) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (http_get(monitor_port, "/metrics").find(needle) != std::string::npos) return true;
        std::this_thread::sleep_for(10ms);
    }
    return http_get(monitor_port, "/metrics").find(needle) != std::string::npos;
}

struct LaunchSpec {
    std::string binary_path;
    std::string python_exe;
    std::string python_root;
    std::string model_dir;
    std::string role;
    std::string cuda_visible_devices;
    std::string direction = "read";
    std::string instance_id;
    std::size_t tp_size = 1;
    std::size_t max_blocks = 32;
    int master_port = 29700;
    std::size_t dram_kv_blocks = 0;
};

// RAII 拉起真实 laoyao-infer 进程，持续抽干 stderr 防止管道阻塞，析构时 SIGTERM 优雅回收并校验退出码为 0。
class LaoyaoProcess {
public:
    explicit LaoyaoProcess(const LaunchSpec& spec) : name_(spec.instance_id) {
        int pipe_fds[2]{-1, -1};
        CHECK(::pipe(pipe_fds) == 0);

        pid_ = ::fork();
        CHECK(pid_ >= 0);
        if (pid_ == 0) {
#ifdef __linux__
            (void)::prctl(PR_SET_PDEATHSIG, SIGTERM);
#endif
            ::close(pipe_fds[0]);
            ::dup2(pipe_fds[1], STDERR_FILENO);
            ::close(pipe_fds[1]);
            ::setenv("CUDA_VISIBLE_DEVICES", spec.cuda_visible_devices.c_str(), 1);
            ::setenv("PYTHONPATH", spec.python_root.c_str(), 1);
            ::setenv("PYTHONDONTWRITEBYTECODE", "1", 1);

            std::vector<std::string> argv_storage{
                spec.binary_path,
                "--listen",
                "127.0.0.1:0",
                "--monitor_address",
                "127.0.0.1:0",
                "--role",
                spec.role,
                "--model_path",
                spec.model_dir,
                "--worker_python",
                spec.python_exe,
                "--page_size",
                "4",
                "--max_model_len",
                "256",
                "--max_blocks",
                std::to_string(spec.max_blocks),
                "--max_batch_size",
                "16",
                "--tp_size",
                std::to_string(spec.tp_size),
                "--master_port",
                std::to_string(spec.master_port),
                "--kv_transfer_backend",
                "nixl",
                "--kv_transfer_direction",
                spec.direction,
                "--kv_transfer_instance_id",
                spec.instance_id,
            };
            if (spec.dram_kv_blocks > 0) {
                argv_storage.push_back("--dram_kv_blocks");
                argv_storage.push_back(std::to_string(spec.dram_kv_blocks));
            }
            std::vector<char*> argv;
            for (auto& s : argv_storage) argv.push_back(s.data());
            argv.push_back(nullptr);
            ::execv(spec.binary_path.c_str(), argv.data());
            ::_exit(127);
        }
        ::close(pipe_fds[1]);

        drain_thread_ = std::thread([this, fd = pipe_fds[0]] {
            char buf[1024];
            while (true) {
                const ssize_t n = ::read(fd, buf, sizeof(buf));
                if (n <= 0) break;
                std::lock_guard lock(mutex_);
                stderr_log_.append(buf, static_cast<std::size_t>(n));
                if (!ready_) {
                    const auto pos = stderr_log_.find("laoyao-infer ready:");
                    if (pos != std::string::npos && stderr_log_.find('\n', pos) != std::string::npos) {
                        ready_line_ = stderr_log_.substr(pos, stderr_log_.find('\n', pos) - pos);
                        ready_ = true;
                        cv_.notify_all();
                    }
                }
            }
            ::close(fd);
            std::lock_guard lock(mutex_);
            eof_ = true;
            cv_.notify_all();
        });

        std::unique_lock lock(mutex_);
        const bool ok = cv_.wait_for(lock, 90s, [this] { return ready_ || eof_; });
        if (!ok || !ready_) {
            std::cerr << "[" << name_ << "] failed to become ready. stderr:\n" << stderr_log_ << '\n';
            CHECK(false);
        }
        grpc_port_ = parse_key_int(ready_line_, "(port=");
        monitor_port_ = parse_key_int(ready_line_, "monitor_port=");
        CHECK(grpc_port_ > 0 && monitor_port_ > 0);
        address_ = "127.0.0.1:" + std::to_string(grpc_port_);
    }

    ~LaoyaoProcess() { stop_and_check(); }

    const std::string& address() const { return address_; }
    int monitor_port() const { return monitor_port_; }

    void stop_and_check() {
        if (pid_ <= 0) return;
        (void)::kill(pid_, SIGTERM);
        int status = 0;
        const pid_t w = ::waitpid(pid_, &status, 0);
        pid_ = -1;
        if (drain_thread_.joinable()) drain_thread_.join();
        if (w <= 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            std::cerr << "[" << name_ << "] abnormal exit (status=" << status << "). stderr:\n" << stderr_log_ << '\n';
            CHECK(false);
        }
    }

private:
    std::string name_;
    pid_t pid_ = -1;
    int grpc_port_ = 0;
    int monitor_port_ = 0;
    std::string address_;
    std::thread drain_thread_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::string stderr_log_;
    std::string ready_line_;
    bool ready_ = false;
    bool eof_ = false;
};

struct RpcOutcome {
    std::vector<TokenId> tokens;
    bool handoff_complete = false;
    std::string handoff_source;
    std::string handoff_export_id;
    std::optional<wire::FinishReason> finish_reason;
    bool grpc_ok = false;
};

RpcOutcome run_grpc_request(const std::string& addr, const std::string& req_id, const std::vector<TokenId>& prompt,
                            std::size_t max_new_tokens, wire::Stage stage,
                            std::optional<RemoteKVHint> hint = std::nullopt) {
    auto ch = grpc::CreateChannel(addr, grpc::InsecureChannelCredentials());
    auto stub = wire::RequestService::NewStub(ch);
    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() + 30s);
    auto stream = stub->Run(&ctx);

    wire::RequestCommand cmd;
    auto* sub = cmd.mutable_submit();
    sub->set_request_id(req_id);
    for (const auto t : prompt) sub->add_prompt_token_ids(t);
    sub->set_max_new_tokens(max_new_tokens);
    sub->set_entry_stage(stage);
    if (hint) {
        auto* rk = sub->mutable_remote_kv();
        rk->set_source_address(hint->source_address);
        rk->set_export_id(hint->export_id);
        rk->set_mode(hint->mode == RemoteKVHint::Mode::RequestHandoff ? wire::RemoteKVHint::MODE_REQUEST_HANDOFF
                                                                      : wire::RemoteKVHint::MODE_PREFIX_PULL);
    }
    CHECK(stream->Write(cmd));
    CHECK(stream->WritesDone());

    RpcOutcome out;
    wire::RequestEvent ev;
    while (stream->Read(&ev)) {
        CHECK(ev.request_id() == req_id);
        for (const auto t : ev.new_token_ids()) out.tokens.push_back(t);
        if (ev.has_handoff_complete()) {
            out.handoff_complete = true;
            out.handoff_source = ev.handoff_complete().source_address();
            out.handoff_export_id = ev.handoff_complete().export_id();
        } else if (ev.has_finish_reason()) {
            out.finish_reason = ev.finish_reason();
        }
    }
    out.grpc_ok = stream->Finish().ok();
    return out;
}

std::vector<TokenId> run_pd_handoff_once(const std::string& p_addr, const std::string& d_addr,
                                         const std::string& req_id, const std::vector<TokenId>& prompt,
                                         std::size_t max_new_tokens) {
    const auto p_out = run_grpc_request(p_addr, req_id, prompt, max_new_tokens, wire::STAGE_PREFILL);
    CHECK(p_out.grpc_ok && p_out.handoff_complete);
    CHECK(!p_out.handoff_source.empty() && !p_out.handoff_export_id.empty());
    CHECK(p_out.tokens.size() == 1);

    const RemoteKVHint hint{p_out.handoff_source, p_out.handoff_export_id, RemoteKVHint::Mode::RequestHandoff};
    const auto d_out = run_grpc_request(d_addr, req_id, prompt, max_new_tokens, wire::STAGE_DECODE, hint);
    CHECK(d_out.grpc_ok && d_out.finish_reason == wire::FINISH_LENGTH);
    CHECK(d_out.tokens.size() == max_new_tokens - 1);

    std::vector<TokenId> all = p_out.tokens;
    all.insert(all.end(), d_out.tokens.begin(), d_out.tokens.end());
    return all;
}

// 1 & 2. 双卡真实 NIXL P(GPU 0) -> D(GPU 1) 交接（支持 READ 与 WRITE 双向，P/D 刻意使用不同 max_blocks 验证 Layer-First stride）。
void test_llama_2gpu_pd_handoff(const std::string& bin, const std::string& py, const std::string& py_root,
                                const std::string& model_dir, const std::string& direction, int base_port,
                                const std::vector<TokenId>& ref_a, const std::vector<TokenId>& ref_b,
                                const std::vector<TokenId>& ref_exact) {
    // P 同时开启共享 HostDRAM 池（16 块），验证 VRAM + HostDRAM 双层池 NIXL 注册与回收闭环。
    LaoyaoProcess p({bin, py, py_root, model_dir, "prefill", "0", direction, "p-" + direction, 1, 32, base_port, 16});
    LaoyaoProcess d({bin, py, py_root, model_dir, "decode", "1", direction, "d-" + direction, 1, 64, base_port + 1});

    // 非对齐尾页 prompt (len=10, page_size=4)
    const auto got_a = run_pd_handoff_once(p.address(), d.address(), "pd-a-" + direction, kPromptA, ref_a.size());
    CHECK(got_a == ref_a);
    CHECK(wait_metrics_contains(p.monitor_port(), "laoyao_requests_finished_total 1\n"));
    CHECK(wait_metrics_contains(p.monitor_port(), "laoyao_active_requests 0\n"));

    // 共享前 4 tokens 的第二次请求（复用已加载的对端 NIXL agent metadata + D 侧 Radix 命中）
    const auto got_b = run_pd_handoff_once(p.address(), d.address(), "pd-b-" + direction, kPromptB, ref_b.size());
    CHECK(got_b == ref_b);
    CHECK(wait_metrics_contains(p.monitor_port(), "laoyao_requests_finished_total 2\n"));
    CHECK(wait_metrics_contains(p.monitor_port(), "laoyao_active_requests 0\n"));

    // 整页对齐 prompt (len=8, 无未满尾页)
    const auto got_exact =
        run_pd_handoff_once(p.address(), d.address(), "pd-exact-" + direction, kPromptExact, ref_exact.size());
    CHECK(got_exact == ref_exact);
    CHECK(wait_metrics_contains(p.monitor_port(), "laoyao_requests_finished_total 3\n"));
    CHECK(wait_metrics_contains(p.monitor_port(), "laoyao_active_requests 0\n"));

    std::cout << "[PASS] Real 2-GPU NIXL P->D handoff (" << direction
              << ", mismatched max_blocks 32 vs 64, partial tail + shared prefix + exact page)" << std::endl;
}

// 3. 真实多卡 P1(GPU 0) -> D1(GPU 1) 解码跨页发布新满页 -> P2(GPU 2) 经 BlockHash[] PrefixPull 从 D1 回拉 12 tokens 前缀续算。
void test_llama_prefix_pull_and_d2p_return(const std::string& bin, const std::string& py, const std::string& py_root,
                                           const std::string& model_dir, int base_port,
                                           const std::vector<TokenId>& ref_a, const std::vector<TokenId>& ref_turn2) {
    LaoyaoProcess p1({bin, py, py_root, model_dir, "prefill", "0", "read", "p1-pfx", 1, 32, base_port});
    LaoyaoProcess d1({bin, py, py_root, model_dir, "decode", "1", "read", "d1-pfx", 1, 64, base_port + 1});
    LaoyaoProcess p2({bin, py, py_root, model_dir, "prefill", "2", "read", "p2-pfx", 1, 48, base_port + 2});

    // Turn 1: P1 Prefill 10 tokens -> D1 Decode 5 tokens（总长 15，D1 跨 12 tokens 边界发布第 3 个满页！）
    const auto turn1 = run_pd_handoff_once(p1.address(), d1.address(), "turn-1", kPromptA, ref_a.size());
    CHECK(turn1 == ref_a);
    CHECK(wait_metrics_contains(p1.monitor_port(), "laoyao_active_requests 0\n"));
    CHECK(wait_metrics_contains(d1.monitor_port(), "laoyao_active_requests 0\n"));

    // Turn 2: prompt = kPromptA (10) + turn1[0..2) (2) + new_user [71, 72] = 14 tokens（前 12 tokens 完整命中 D1 的 3 个满页）。
    std::vector<TokenId> turn2_prompt = kPromptA;
    turn2_prompt.push_back(turn1[0]);
    turn2_prompt.push_back(turn1[1]);
    turn2_prompt.push_back(71);
    turn2_prompt.push_back(72);

    const RemoteKVHint d1_hint{d1.address(), "", RemoteKVHint::Mode::PrefixPull};
    const auto p2_out = run_grpc_request(p2.address(), "turn-2", turn2_prompt, 1, wire::STAGE_PREFILL, d1_hint);
    CHECK(p2_out.grpc_ok && p2_out.finish_reason == wire::FINISH_LENGTH);
    CHECK(p2_out.tokens.size() == 1 && p2_out.tokens[0] == ref_turn2[0]);
    // 验证 P2 真实经 NIXL 从 D1 拉回了前 12 tokens 前缀并在本地 Radix 命中 12 tokens。
    CHECK(wait_metrics_contains(p2.monitor_port(), "laoyao_prefix_hit_tokens_total 12\n"));

    // 再测 P1 -> P2 PrefixPull（P2 拉取 P1 上未拉过的新前缀）。
    const std::vector<TokenId> p1_warm{11, 22, 33, 44, 55, 66, 77, 88, 99};
    const auto w_out = run_grpc_request(p1.address(), "p1-warm", p1_warm, 1, wire::STAGE_PREFILL);
    CHECK(w_out.grpc_ok && w_out.finish_reason == wire::FINISH_LENGTH);

    const RemoteKVHint p1_hint{p1.address(), "", RemoteKVHint::Mode::PrefixPull};
    const auto p2_p1_out = run_grpc_request(p2.address(), "p2-pull-p1", p1_warm, 1, wire::STAGE_PREFILL, p1_hint);
    CHECK(p2_p1_out.grpc_ok && p2_p1_out.finish_reason == wire::FINISH_LENGTH);
    CHECK(p2_p1_out.tokens == w_out.tokens);
    // 12 (from D1) + 8 (from P1, two full 4-token pages) = 20 prefix hit tokens!
    CHECK(wait_metrics_contains(p2.monitor_port(), "laoyao_prefix_hit_tokens_total 20\n"));

    std::cout << "[PASS] Real 3-GPU NIXL D->P multi-turn prefix return (12 tok) + P1->P2 PrefixPull (8 tok)"
              << std::endl;
}

// 4. 混合架构 Mini-K3.1p (MLA + KDA LinearState) 双卡真实 NIXL P(GPU 0) -> D(GPU 1) 交接。
void test_hybrid_kimi_k3_2gpu_pd_handoff(const std::string& bin, const std::string& py, const std::string& py_root,
                                         const std::string& kimi_dir, int base_port,
                                         const std::vector<TokenId>& kimi_ref_a) {
    LaoyaoProcess p({bin, py, py_root, kimi_dir, "prefill", "0", "read", "kimi-p", 1, 32, base_port});
    LaoyaoProcess d({bin, py, py_root, kimi_dir, "decode", "1", "read", "kimi-d", 1, 48, base_port + 1});

    const auto got = run_pd_handoff_once(p.address(), d.address(), "kimi-pd-a", kPromptA, kimi_ref_a.size());
    CHECK(got == kimi_ref_a);
    CHECK(wait_metrics_contains(p.monitor_port(), "laoyao_requests_finished_total 1\n"));
    CHECK(wait_metrics_contains(p.monitor_port(), "laoyao_active_requests 0\n"));

    std::cout << "[PASS] Real 2-GPU NIXL Hybrid MLA+KDA (Mini-K3.1p) P->D handoff token-for-token match"
              << std::endl;
}

// 5. 4-GPU 跨进程多卡并行：TP=2 P(GPU 0,1) -> TP=2 D(GPU 2,3) 并发 rank-0/rank-1 NIXL 传输。
void test_llama_4gpu_tp2_pd_handoff(const std::string& bin, const std::string& py, const std::string& py_root,
                                    const std::string& model_dir, int base_port, const std::vector<TokenId>& ref_a) {
    LaoyaoProcess p({bin, py, py_root, model_dir, "prefill", "0,1", "read", "tp2-p", 2, 32, base_port});
    LaoyaoProcess d({bin, py, py_root, model_dir, "decode", "2,3", "read", "tp2-d", 2, 48, base_port + 1});

    const auto got = run_pd_handoff_once(p.address(), d.address(), "tp2-pd-a", kPromptA, ref_a.size());
    CHECK(got == ref_a);
    CHECK(wait_metrics_contains(p.monitor_port(), "laoyao_requests_finished_total 1\n"));
    CHECK(wait_metrics_contains(p.monitor_port(), "laoyao_active_requests 0\n"));

    std::cout << "[PASS] Real 4-GPU TP=2 P(GPU 0,1) -> TP=2 D(GPU 2,3) NIXL handoff token-for-token match"
              << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 12);
    const std::string binary_path = argv[1];
    const std::string python_exe = argv[2];
    const std::string python_root = argv[3];
    const std::string llama_dir = argv[4];
    const std::string kimi_dir = argv[5];
    const auto llama_ref_a = parse_csv_tokens(argv[6]);
    const auto llama_ref_b = parse_csv_tokens(argv[7]);
    const auto llama_ref_exact = parse_csv_tokens(argv[8]);
    const auto llama_ref_turn2 = parse_csv_tokens(argv[9]);
    const auto kimi_ref_a = parse_csv_tokens(argv[10]);
    const int base_port = std::stoi(argv[11]);

    test_llama_2gpu_pd_handoff(binary_path, python_exe, python_root, llama_dir, "read", base_port, llama_ref_a,
                               llama_ref_b, llama_ref_exact);
    test_llama_2gpu_pd_handoff(binary_path, python_exe, python_root, llama_dir, "write", base_port + 10, llama_ref_a,
                               llama_ref_b, llama_ref_exact);
    test_llama_prefix_pull_and_d2p_return(binary_path, python_exe, python_root, llama_dir, base_port + 20, llama_ref_a,
                                          llama_ref_turn2);
    test_hybrid_kimi_k3_2gpu_pd_handoff(binary_path, python_exe, python_root, kimi_dir, base_port + 30, kimi_ref_a);
    test_llama_4gpu_tp2_pd_handoff(binary_path, python_exe, python_root, llama_dir, base_port + 40, llama_ref_a);
    return 0;
}
