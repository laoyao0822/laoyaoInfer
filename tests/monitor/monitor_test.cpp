#include "../scheduler/check.h"
#include "engine/worker_channel/in_process_worker_channel.h"
#include "monitor/instance_monitor.h"
#include "monitor/monitor_http_server.h"
#include "request_service.grpc.pb.h"
#include "runtime/instance_runtime.h"

#include <arpa/inet.h>
#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using namespace laoyao::infer;

namespace {

using namespace std::chrono_literals;

struct HttpResponse {
    int status = 0;
    std::string raw;
    std::string body;
};

HttpResponse http_request(int port, std::string_view req) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<std::uint16_t>(port));
    CHECK(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    CHECK(::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);

    std::size_t sent = 0;
    while (sent < req.size()) {
        const ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
        CHECK(n > 0);
        sent += static_cast<std::size_t>(n);
    }

    std::string raw;
    char buf[1024];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);

    HttpResponse resp;
    resp.raw = raw;
    const auto sp1 = raw.find(' ');
    if (sp1 != std::string::npos) {
        const auto sp2 = raw.find(' ', sp1 + 1);
        if (sp2 != std::string::npos) resp.status = std::stoi(raw.substr(sp1 + 1, sp2 - sp1 - 1));
    }
    const auto sep = raw.find("\r\n\r\n");
    if (sep != std::string::npos) resp.body = raw.substr(sep + 4);
    return resp;
}

template <class Predicate>
bool wait_until(Predicate&& pred) {
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(2ms);
    }
    return pred();
}

std::vector<WorkerSpec> make_tp2_tiered_specs() {
    const std::vector<CacheGroupSpec> groups{{.kind = CacheGroupKind::Full}};
    const std::vector<LocalPoolSpec> pools{
        {.local_pool_id = 0, .available_blocks = 16, .group_indices = {0}, .tier = PoolTier::DeviceHBM},
        {.local_pool_id = 1, .available_blocks = 32, .group_indices = {0}, .tier = PoolTier::HostDRAM},
    };
    return {
        {0, 4, groups, pools},
        {1, 4, groups, pools},
    };
}

void instance_monitor_multi_dp_kv_bottleneck_and_concurrency() {
    bool threw = false;
    try {
        (void)InstanceMonitor(0, true);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    InstanceMonitor monitor(/*dp_size=*/2, /*enable_metrics=*/true);
    CHECK(monitor.healthy() && monitor.metrics_enabled() && monitor.dp_size() == 2);

    // DP 0 有 2 个 HBM 池（可用 6/16 与 3/16），应取瓶颈池 3/16；
    // DP 1 有 1 个 HBM 池（可用 10/16）；两个共享 DRAM 池（可用 40/64 与 20/32）应累加为 60/96。
    const std::vector<PoolCapacity> caps{
        {.total = 16, .free = 6, .reserved = 0},   // pool 0: DP 0 HBM, avail=6
        {.total = 16, .free = 5, .reserved = 2},   // pool 1: DP 0 HBM, avail=3 (瓶颈)
        {.total = 16, .free = 10, .reserved = 0},  // pool 2: DP 1 HBM, avail=10
        {.total = 64, .free = 40, .reserved = 0},  // pool 3: DRAM, avail=40
        {.total = 32, .free = 20, .reserved = 0},  // pool 4: DRAM, avail=20
    };
    const std::vector<PoolMeta> metas{
        {.tier = PoolTier::DeviceHBM, .domain_id = 0},
        {.tier = PoolTier::DeviceHBM, .domain_id = 0},
        {.tier = PoolTier::DeviceHBM, .domain_id = 1},
        {.tier = PoolTier::HostDRAM, .domain_id = 0},
        {.tier = PoolTier::HostDRAM, .domain_id = 0},
    };
    const std::vector<std::pair<std::size_t, std::size_t>> activity{{2, 128}, {5, 512}};
    const std::vector<std::size_t> dp0{0};
    const std::vector<std::size_t> dp1{1};

    monitor.update_scheduler_load({.waiting_requests = 3, .active_requests = 10, .domain_activity = activity});
    monitor.update_kv_load(caps, metas);
    monitor.update_engine_load(/*healthy=*/true, /*in_flight_steps=*/2);

    monitor.on_request_admitted(150);
    monitor.on_request_admitted(250);
    monitor.on_tokens_generated(80);
    monitor.on_request_finished();
    monitor.on_request_cancelled();
    monitor.on_request_failed();
    monitor.on_prefix_hit(64);
    monitor.on_watermark_demote(5);
    monitor.on_watermark_drop(3);
    monitor.on_dram_promote(4);
    // DP 0 首次 1000us，第二次 2000us -> EMA = 0.2 * 2000 + 0.8 * 1000 = 1200.0；DP 1 首次 900us -> 900.0。
    monitor.on_step_completed(dp0, 1000, 4);
    monitor.on_step_completed(dp0, 2000, 5);
    monitor.on_step_completed(dp1, 900, 0);
    monitor.on_dummy_steps(4);
    monitor.publish();

    // 内部控制线程零锁读 domains() 与外部快照完全一致。
    const auto doms = monitor.domains();
    CHECK(doms.size() == 2);
    CHECK(doms[0].domain_id == 0 && doms[0].active_requests == 2 && doms[0].active_tokens == 128 &&
          doms[0].hbm_free_pages == 3 && doms[0].hbm_total_pages == 16 && doms[0].ema_step_latency_us == 1200.0);
    CHECK(doms[1].domain_id == 1 && doms[1].active_requests == 5 && doms[1].active_tokens == 512 &&
          doms[1].hbm_free_pages == 10 && doms[1].hbm_total_pages == 16 && doms[1].ema_step_latency_us == 900.0);

    const auto load = monitor.load_snapshot();
    CHECK(load != nullptr && load->healthy && load->waiting_requests == 3 && load->active_requests == 10 &&
          load->in_flight_steps == 2 && load->dram_free_pages == 60 && load->dram_total_pages == 96);
    CHECK(load->domains == std::vector<DomainLoad>(doms.begin(), doms.end()));

    const auto metrics = monitor.metrics_snapshot();
    CHECK(metrics != nullptr && metrics->version == load->version && metrics->requests_admitted_total == 2 &&
          metrics->requests_finished_total == 1 && metrics->requests_cancelled_total == 1 &&
          metrics->requests_failed_total == 1 && metrics->prompt_tokens_total == 400 &&
          metrics->generated_tokens_total == 80 && metrics->prefix_hit_tokens_total == 64 &&
          metrics->watermark_demote_pages_total == 5 && metrics->watermark_drop_pages_total == 3 &&
          metrics->dram_promote_pages_total == 4 &&
          metrics->executed_steps_total == 3 && metrics->dummy_steps_total == 4 &&
          metrics->mtp_accepted_tokens_total == 9 && metrics->last_step_latency_us == 900);

    // 关闭 enable_metrics 时：热负载（含域步耗时 EMA）常开，冷指标快照恒为空且回调不累计。
    InstanceMonitor no_metrics(/*dp_size=*/1, /*enable_metrics=*/false);
    CHECK(!no_metrics.metrics_enabled() && no_metrics.metrics_snapshot() == nullptr);
    no_metrics.update_scheduler_load({.waiting_requests = 4, .active_requests = 8});
    no_metrics.on_request_admitted(100);
    no_metrics.on_step_completed(dp0, 500, 2);
    no_metrics.publish();
    CHECK(no_metrics.load_snapshot()->waiting_requests == 4);
    CHECK(no_metrics.load_snapshot()->domains[0].ema_step_latency_us == 500.0);
    CHECK(no_metrics.metrics_snapshot() == nullptr);

    // 单写多读并发压测：版本号单调递增，快照内部不变量零撕裂。
    std::atomic<bool> done{false};
    auto reader_fn = [&] {
        std::uint64_t last_ver = 0;
        while (!done.load(std::memory_order_acquire)) {
            const auto l = monitor.load_snapshot();
            const auto m = monitor.metrics_snapshot();
            CHECK(l != nullptr && m != nullptr);
            CHECK(l->version >= last_ver);
            last_ver = l->version;
            if (l->version > 2) {
                CHECK(l->active_requests == l->waiting_requests * 2);
            }
        }
    };
    std::thread r1(reader_fn);
    std::thread r2(reader_fn);
    for (std::size_t i = 1; i <= 200; ++i) {
        monitor.update_scheduler_load({.waiting_requests = i, .active_requests = i * 2});
        monitor.on_request_finished();
        monitor.publish();
    }
    done.store(true, std::memory_order_release);
    r1.join();
    r2.join();
    CHECK(monitor.load_snapshot()->waiting_requests == 200);
    CHECK(monitor.metrics_snapshot()->requests_finished_total == 201);
}

void monitor_http_server_endpoints_and_error_codes() {
    InstanceMonitor monitor(/*dp_size=*/2, /*enable_metrics=*/true);
    const std::vector<PoolCapacity> caps{
        {.total = 16, .free = 3, .reserved = 0},
        {.total = 64, .free = 60, .reserved = 0},
    };
    const std::vector<PoolMeta> metas{
        {.tier = PoolTier::DeviceHBM, .domain_id = 0},
        {.tier = PoolTier::HostDRAM, .domain_id = 0},
    };
    monitor.update_scheduler_load({.waiting_requests = 3, .active_requests = 5});
    monitor.update_kv_load(caps, metas);
    monitor.update_engine_load(/*healthy=*/true, /*in_flight_steps=*/1);
    for (int i = 0; i < 7; ++i) monitor.on_request_finished();
    monitor.on_prefix_hit(32);
    const std::vector<std::size_t> dp0{0};
    monitor.on_step_completed(dp0, 250, 5);
    monitor.publish();

    MonitorHttpServer server(monitor);
    int port = 0;
    CHECK(server.start("127.0.0.1:0", &port) && port > 0 && server.running() && server.bound_port() == port);

    const auto health_ok = http_request(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(health_ok.status == 200 && health_ok.body == "{\"healthy\":true}\n");

    const auto health_query = http_request(port, "GET /health?probe=k8s HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(health_query.status == 200 && health_query.body == "{\"healthy\":true}\n");

    const auto load_resp = http_request(port, "GET /load HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(load_resp.status == 200);
    CHECK(load_resp.body.find("\"healthy\":true") != std::string::npos);
    CHECK(load_resp.body.find("\"waiting_requests\":3") != std::string::npos);
    CHECK(load_resp.body.find("\"dram_free_pages\":60") != std::string::npos);
    CHECK(load_resp.body.find("\"domain_id\":0") != std::string::npos);
    CHECK(load_resp.body.find("\"hbm_free_pages\":3") != std::string::npos);

    const auto metrics_resp = http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(metrics_resp.status == 200);
    CHECK(metrics_resp.body.find("laoyao_instance_healthy 1\n") != std::string::npos);
    CHECK(metrics_resp.body.find("laoyao_domain_hbm_free_pages{domain=\"0\"} 3\n") != std::string::npos);
    CHECK(metrics_resp.body.find("laoyao_requests_finished_total 7\n") != std::string::npos);
    CHECK(metrics_resp.body.find("laoyao_prefix_hit_tokens_total 32\n") != std::string::npos);
    CHECK(metrics_resp.body.find("laoyao_engine_mtp_accepted_tokens_total 5\n") != std::string::npos);

    const auto post_resp = http_request(port, "POST /load HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(post_resp.status == 405 && post_resp.raw.find("Allow: GET") != std::string::npos);

    const auto missing_resp = http_request(port, "GET /unknown HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(missing_resp.status == 404);

    // set_healthy(false) 不依赖控制线程 publish()，/health 立即切 503。
    monitor.set_healthy(false);
    const auto health_down = http_request(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(health_down.status == 503 && health_down.body == "{\"healthy\":false}\n");

    server.stop();
    CHECK(!server.running() && server.bound_port() == 0);

    // enable_metrics=false 时：/health 与 /load 正常 200，/metrics 返回 404。
    InstanceMonitor light_monitor(/*dp_size=*/1, /*enable_metrics=*/false);
    MonitorHttpServer light_server(light_monitor);
    int light_port = 0;
    CHECK(light_server.start("127.0.0.1:0", &light_port) && light_port > 0);
    CHECK(http_request(light_port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").status == 200);
    CHECK(http_request(light_port, "GET /load HTTP/1.1\r\nHost: localhost\r\n\r\n").status == 200);
    CHECK(http_request(light_port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n").status == 404);
    light_server.stop();
}

void run_grpc_prefill(int grpc_port, const std::string& req_id, const std::vector<TokenId>& prompt) {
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

    bool got_handoff = false;
    wire::RequestEvent ev;
    while (stream->Read(&ev)) {
        CHECK(ev.request_id() == req_id);
        if (ev.has_handoff_complete()) got_handoff = true;
    }
    CHECK(stream->Finish().ok());
    CHECK(got_handoff);
}

void instance_runtime_end_to_end_monitor_and_http() {
    ServerArgs args;
    args.listen_address = "127.0.0.1:0";
    args.monitor.monitor_address = "127.0.0.1:0";
    args.monitor.enable_metrics = true;
    args.role = InstanceRole::Prefill;
    args.parallel.tp_size = 2;

    auto channel = std::make_unique<InProcessWorkerChannel>(make_tp2_tiered_specs());
    auto* ch = channel.get();
    ch->set_dispatch_handler([&](std::span<const ExecutionPlan> plans) {
        const auto& p0 = plans[0];
        if (p0.kind == ExecutionKind::Cleanup) return;
        WorkerOutput out{.step_id = p0.step_id, .rank = 0};
        // 每次采样吐 2 个 token，验证 MTP accepted token（2 - 1 = 1）与生成 token 统计。
        for (const auto& req : p0.new_requests) {
            out.items.push_back(
                {req.request_id, req.end, req.sample ? std::vector<TokenId>{42, 43} : std::vector<TokenId>{}, false});
        }
        for (const auto& req : p0.cached_requests) {
            out.items.push_back(
                {req.request_id, req.end, req.sample ? std::vector<TokenId>{42, 43} : std::vector<TokenId>{}, false});
        }
        ch->push_output(std::move(out));
    });

    InstanceRuntime runtime(args, std::move(channel), "rt-monitor-e2e");
    int grpc_port = 0;
    int monitor_port = 0;
    CHECK(runtime.start(&grpc_port, &monitor_port) && grpc_port > 0 && monitor_port > 0);
    CHECK(runtime.monitor_port() == monitor_port);

    // 启动即发布初始 KV 容量：/health 200，/load 立即看到 HBM 16 页与 DRAM 32 页。
    CHECK(http_request(monitor_port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").status == 200);
    const auto initial_load = http_request(monitor_port, "GET /load HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(initial_load.status == 200);
    CHECK(initial_load.body.find("\"hbm_total_pages\":16") != std::string::npos);
    CHECK(initial_load.body.find("\"dram_total_pages\":32") != std::string::npos);

    std::thread loop([&] { runtime.run(); });

    // 连续提交两条同前缀（4 tokens = 1 full page）请求：第 2 条应命中 4 个前缀 token。
    run_grpc_prefill(grpc_port, "req-1", {1, 2, 3, 4});
    run_grpc_prefill(grpc_port, "req-2", {1, 2, 3, 4});

    CHECK(wait_until([&] {
        const auto m = runtime.monitor().metrics_snapshot();
        return m && m->requests_finished_total == 2 && runtime.monitor().load_snapshot()->active_requests == 0;
    }));

    const auto metrics_resp = http_request(monitor_port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(metrics_resp.status == 200);
    CHECK(metrics_resp.body.find("laoyao_requests_admitted_total 2\n") != std::string::npos);
    CHECK(metrics_resp.body.find("laoyao_requests_finished_total 2\n") != std::string::npos);
    CHECK(metrics_resp.body.find("laoyao_prompt_tokens_total 8\n") != std::string::npos);
    CHECK(metrics_resp.body.find("laoyao_generated_tokens_total 4\n") != std::string::npos);
    CHECK(metrics_resp.body.find("laoyao_prefix_hit_tokens_total 4\n") != std::string::npos);
    CHECK(metrics_resp.body.find("laoyao_engine_executed_steps_total 2\n") != std::string::npos);
    CHECK(metrics_resp.body.find("laoyao_engine_mtp_accepted_tokens_total 2\n") != std::string::npos);

    const auto load_resp = http_request(monitor_port, "GET /load HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(load_resp.status == 200);
    CHECK(load_resp.body.find("\"active_requests\":0") != std::string::npos);
    CHECK(load_resp.body.find("\"in_flight_steps\":0") != std::string::npos);

    runtime.stop();
    loop.join();
    CHECK(!runtime.monitor().healthy());
    CHECK(!runtime.monitor().load_snapshot()->healthy);
}

void instance_runtime_worker_crash_flips_health_to_503() {
    ServerArgs args;
    args.listen_address = "127.0.0.1:0";
    args.monitor.monitor_address = "127.0.0.1:0";
    args.role = InstanceRole::Prefill;
    args.parallel.tp_size = 2;

    auto channel = std::make_unique<InProcessWorkerChannel>(make_tp2_tiered_specs());
    auto* ch = channel.get();

    InstanceRuntime runtime(args, std::move(channel), "rt-monitor-crash");
    int grpc_port = 0;
    int monitor_port = 0;
    CHECK(runtime.start(&grpc_port, &monitor_port) && monitor_port > 0);
    CHECK(http_request(monitor_port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").status == 200);

    // 1) 未进入 run() 时直接模拟 Worker 崩溃：wakeup 回调立即将原子健康位置 false，/health 实时返回 503。
    // 先启动另一个独立实例验证完整 run() 在途崩溃：
    {
        std::atomic<bool> in_flight_dispatched{false};
        auto ch2_owner = std::make_unique<InProcessWorkerChannel>(
            make_tp2_tiered_specs(),
            [&](std::span<const ExecutionPlan>) { in_flight_dispatched.store(true, std::memory_order_release); });
        auto* ch2 = ch2_owner.get();
        InstanceRuntime rt2(args, std::move(ch2_owner), "rt-monitor-crash-2");
        int g2 = 0, m2 = 0;
        CHECK(rt2.start(&g2, &m2) && m2 > 0);
        std::thread loop([&] { rt2.run(); });

        GatewayRequest req;
        req.request_id = "crash-req";
        req.prompt_token_ids = {1, 2, 3, 4};
        req.max_new_tokens = 4;
        CHECK(rt2.io().try_submit(std::move(req)));
        CHECK(wait_until([&] { return in_flight_dispatched.load(std::memory_order_acquire); }));

        ch2->report_error("simulated worker crash");
        loop.join();
        CHECK(!rt2.monitor().healthy());
        CHECK(!rt2.monitor().load_snapshot()->healthy);
        CHECK(rt2.monitor().metrics_snapshot()->requests_failed_total == 1);
    }

    // 2) 验证外部 HTTP 探测在 Worker 崩溃瞬间即可观察到 503 Service Unavailable。
    ch->report_error("cuda oom");
    const auto down = http_request(monitor_port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(down.status == 503 && down.body == "{\"healthy\":false}\n");
}

}  // namespace

int main() {
    instance_monitor_multi_dp_kv_bottleneck_and_concurrency();
    monitor_http_server_endpoints_and_error_codes();
    instance_runtime_end_to_end_monitor_and_http();
    instance_runtime_worker_crash_flips_health_to_503();
    return 0;
}
