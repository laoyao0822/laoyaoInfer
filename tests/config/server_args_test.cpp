#include "../scheduler/check.h"
#include "config/options.h"
#include "config/server_args.h"

#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

using namespace laoyao::infer;

namespace {

ServerArgs parse(std::initializer_list<const char*> argv) {
    return ServerArgs::parse(static_cast<int>(argv.size()), argv.begin());
}

template <class Error, class Operation>
bool rejects(Operation operation) {
    try {
        operation();
    } catch (const Error&) {
        return true;
    }
    return false;
}

void parse_instance_args(const char* config_path, const char* grouped_path) {
    const auto defaults = parse({"infer"});
    CHECK(defaults.listen_address == "127.0.0.1:50051");
    CHECK(defaults.role == InstanceRole::Prefill);
    CHECK(defaults.scheduler.schedule_policy == SchedulePolicyKind::Fcfs);
    CHECK(defaults.scheduler.dp_balance_policy == DpBalancePolicy::PrefixAffinity);
    CHECK(defaults.scheduler.max_batch_size == 128);
    CHECK(defaults.scheduler.max_batch_tokens == 16384);
    CHECK(defaults.scheduler.chunked_prefill_size == 16384);
    CHECK(defaults.scheduler.max_in_flight_steps == 2);
    CHECK(defaults.parallel == (ParallelArgs{1, 1, 1, 1, 1}));
    CHECK(defaults.monitor == (MonitorArgs{"", true}));
    CHECK(defaults.engine.model_path.empty() && defaults.engine.page_size == 16 &&
          defaults.engine.gpu_memory_utilization == 0.85 && defaults.engine.dram_kv_gb == 0.0 &&
          defaults.engine.dram_kv_blocks == 0 && defaults.engine.dram_kv_hugepage_size == HugePageSize::None &&
          !defaults.engine.enable_cuda_graph && defaults.engine.cuda_graph_max_bs == 0 &&
          defaults.engine.cuda_graph_capture_sizes.empty() &&
          defaults.engine.cache_namespace == "default" && defaults.engine.handshake_timeout_ms == 600000 &&
          defaults.engine.shutdown_timeout_ms == 20000);
    CHECK(defaults.kv_manager == KVManagerArgs{});
    CHECK(defaults.kv_transfer == KVTransferArgs{});
    CHECK(defaults.kv_transfer.backend.empty() && defaults.kv_transfer.direction == "read" &&
          defaults.kv_transfer.export_ttl_ms == 30000 && defaults.kv_transfer.rpc_timeout_ms == 5000);
    CHECK(!defaults.kv_manager.enable_watermark && defaults.kv_manager.hbm_high_watermark == 0.85 &&
          defaults.kv_manager.hbm_low_watermark == 0.75 && defaults.kv_manager.max_demote_per_step == 32 &&
          defaults.kv_manager.max_drop_per_step == 64);
    const auto configured = parse({"infer", "--config", config_path});
    CHECK(configured.listen_address == "127.0.0.1:0");
    CHECK(configured.role == InstanceRole::Decode);
    CHECK(configured.scheduler.schedule_policy == SchedulePolicyKind::Fcfs);
    CHECK(configured.scheduler.dp_balance_policy == DpBalancePolicy::LeastLoaded);
    CHECK(configured.scheduler.max_batch_size == 64);
    CHECK(configured.scheduler.max_batch_tokens == 4096);
    CHECK(configured.scheduler.chunked_prefill_size == 2048);
    CHECK(configured.scheduler.max_in_flight_steps == 1);
    CHECK(configured.parallel == (ParallelArgs{4, 2, 1, 2, 8}));
    CHECK(configured.monitor == (MonitorArgs{"127.0.0.1:9090", false}));
    CHECK(configured.engine.model_path == "/models/llama" && configured.engine.page_size == 8 &&
          configured.engine.gpu_memory_utilization == 0.75 && configured.engine.max_model_len == 4096 &&
          configured.engine.max_blocks == 128 && configured.engine.dram_kv_gb == 32.5 &&
          configured.engine.dram_kv_blocks == 512 && configured.engine.dram_kv_hugepage_size == HugePageSize::Size2MB &&
          configured.engine.enable_cuda_graph && configured.engine.cuda_graph_max_bs == 32 &&
          configured.engine.cuda_graph_capture_sizes.empty() &&
          configured.engine.dtype == "bfloat16" && configured.engine.cache_namespace == "llama-prod" &&
          configured.engine.master_port == 29600);
    CHECK(configured.kv_manager == (KVManagerArgs{true, 0.80, 0.60, 0.88, 0.70, 16, 32}));
    CHECK(parse({"infer", "--config", grouped_path}).listen_address == "127.0.0.1:7001");
    const auto overridden = parse({"infer", "--listen", "[::1]:9001", "--role", "prefill",
                                   "--schedule_policy=fcfs", "--dp_balance_policy=round_robin",
                                   "--max_batch_size=32", "--max_in_flight_steps=3",
                                   "--tp_size=8", "--pp_size=1", "--monitor_address=0.0.0.0:9191",
                                   "--enable_metrics=true", "--model_path=/tmp/override", "--page_size=32",
                                   "--dram_kv_gb=16", "--dram_kv_blocks=256", "--dram_kv_hugepage_size=1GB",
                                   "--enable_watermark=false", "--hbm_high_watermark=0.90", "--max_demote_per_step=8",
                                   "--config", config_path});
    CHECK(overridden.listen_address == "[::1]:9001");
    CHECK(overridden.role == InstanceRole::Prefill);
    CHECK(parse({"infer", "--role", "hybrid"}).role == InstanceRole::Hybrid);
    CHECK(overridden.scheduler.schedule_policy == SchedulePolicyKind::Fcfs);
    CHECK(overridden.scheduler.dp_balance_policy == DpBalancePolicy::RoundRobin);
    CHECK(overridden.scheduler.max_batch_size == 32);
    CHECK(overridden.scheduler.max_in_flight_steps == 3);
    CHECK(overridden.parallel == (ParallelArgs{8, 1, 1, 2, 8}));
    CHECK(overridden.monitor == (MonitorArgs{"0.0.0.0:9191", true}));
    CHECK(overridden.engine.model_path == "/tmp/override" && overridden.engine.page_size == 32 &&
          overridden.engine.dram_kv_gb == 16.0 && overridden.engine.dram_kv_blocks == 256 &&
          overridden.engine.dram_kv_hugepage_size == HugePageSize::Size1GB);
    CHECK(parse({"infer", "--config", config_path, "--dram_kv_hugepage_size=none"}).engine.dram_kv_hugepage_size ==
          HugePageSize::None);
    const auto cg_explicit = parse({"infer", "--config", config_path, "--cuda_graph_max_bs=0",
                                    "--cuda_graph_capture_sizes=[1, 2, 4, 16]"});
    CHECK(cg_explicit.engine.enable_cuda_graph && cg_explicit.engine.cuda_graph_max_bs == 0 &&
          cg_explicit.engine.cuda_graph_capture_sizes == (std::vector<std::size_t>{1, 2, 4, 16}));
    CHECK(!parse({"infer", "--config", config_path, "--enable_cuda_graph=false"}).engine.enable_cuda_graph);
    const auto lin_cfg = parse({"infer", "--linear_state_slots=257", "--linear_state_memory_fraction=0.4"});
    CHECK(lin_cfg.engine.linear_state_slots == 257 && lin_cfg.engine.linear_state_memory_fraction == 0.4);
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--linear_state_memory_fraction=1.0"}); }));
    CHECK(!overridden.kv_manager.enable_watermark && overridden.kv_manager.hbm_high_watermark == 0.90 &&
          overridden.kv_manager.hbm_low_watermark == 0.60 && overridden.kv_manager.max_demote_per_step == 8 &&
          overridden.kv_manager.kda_checkpoint_interval == 256 &&
          overridden.kv_manager.kda_decode_snapshot_mode == DecodeSnapshotMode::LatestOnly);
    const auto kda_cfg = parse({"infer", "--kda_checkpoint_interval=0", "--kda_decode_snapshot_mode=periodic"});
    CHECK(kda_cfg.kv_manager.kda_checkpoint_interval == 0 &&
          kda_cfg.kv_manager.kda_decode_snapshot_mode == DecodeSnapshotMode::Periodic);
    CHECK(parse({"infer", "--kda_decode_snapshot_mode=off"}).kv_manager.kda_decode_snapshot_mode ==
          DecodeSnapshotMode::Off);
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--kda_decode_snapshot_mode=invalid"}); }));
    const auto kt = parse({"infer", "--kv_transfer_backend=nixl", "--kv_transfer_direction=write",
                           "--kv_transfer_export_ttl_ms=12000", "--kv_transfer_rpc_timeout_ms=3000",
                           "--kv_transfer_advertise_address=10.0.0.1:50051", "--kv_transfer_instance_id=p0"});
    CHECK(kt.kv_transfer == (KVTransferArgs{"nixl", "write", 12000, 3000, "10.0.0.1:50051", "p0"}));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--kv_transfer_backend=unknown"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--kv_transfer_direction=push"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--kv_transfer_export_ttl_ms=0"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--kv_transfer_rpc_timeout_ms=0"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--schedule_policy", "other"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--dp_balance_policy", "invalid"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--schedule_policy", "fcfs-maxbatch"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--max_batch_size", "0"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--max_batch_tokens", "0"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--chunked_prefill_size", "0"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--max_in_flight_steps", "0"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--tp_size", "0"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--pp_size", "0"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--ep_size", "0"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--dp_size=2", "--ep_size=1"}); }));
    const auto kda_only = parse({"infer", "--dp_size=2", "--ep_size=1", "--kda_tp_size=2"});
    CHECK(kda_only.parallel.resolved_kda_tp_size() == 2 && kda_only.parallel.lockstep_group_size() == 2);
    const auto kda_sub = parse({"infer", "--dp_size=4", "--tp_size=1", "--ep_size=4", "--kda_tp_size=2"});
    CHECK(kda_sub.parallel.resolved_kda_tp_size() == 2 && kda_sub.parallel.lockstep_group_size() == 4);
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--dp_size=3", "--ep_size=1", "--kda_tp_size=3"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--dp_size=4", "--tp_size=2", "--ep_size=4", "--kda_tp_size=1"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--dp_size=4", "--tp_size=1", "--ep_size=4", "--kda_tp_size=6"}); }));
    // PCP (Prefill Context Parallelism) 配置校验与 fail-fast。
    const auto pcp8 = parse({"infer", "--role=prefill", "--dp_size=1", "--cp_size=8", "--tp_size=1", "--ep_size=8"});
    CHECK(pcp8.parallel.cp_size == 8 && pcp8.parallel.resolved_kda_tp_size() == 8 &&
          pcp8.parallel.lockstep_group_size() == 8);
    const auto pcp4_no_ep = parse({"infer", "--role=prefill", "--dp_size=1", "--cp_size=4", "--tp_size=1", "--ep_size=1"});
    CHECK(pcp4_no_ep.parallel.resolved_kda_tp_size() == 4 && pcp4_no_ep.parallel.lockstep_group_size() == 4);
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--role=decode", "--cp_size=2"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--role=hybrid", "--cp_size=2"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--role=prefill", "--cp_size=2", "--tp_size=2"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--role=prefill", "--cp_size=2", "--pp_size=2"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--role=prefill", "--cp_size=16"}); }));
    CHECK(rejects<std::invalid_argument>(
        [] { parse({"infer", "--role=prefill", "--cp_size=2", "--enable_cuda_graph=true"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--page_size=0"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--gpu_memory_utilization=1.5"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--gpu_memory_utilization=0"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--dram_kv_gb=-1"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--dram_kv_hugepage_size=4MB"}); }));
    const auto qkv = parse({"infer", "--kv_cache_dtype=fp8_ds_mla", "--indexer_kv_dtype=mxfp4",
                            "--linear_state_dtype=bf16", "--draft_kv_cache_dtype=fp8_e4m3"});
    CHECK(qkv.engine.kv_cache_dtype == "fp8_ds_mla" && qkv.engine.indexer_kv_dtype == "mxfp4" &&
          qkv.engine.linear_state_dtype == "bf16" && qkv.engine.draft_kv_cache_dtype == "fp8_e4m3");
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--kv_cache_dtype=int8"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--indexer_kv_dtype=bf16"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--linear_state_dtype=fp16"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--draft_kv_cache_dtype=mxfp4"}); }));
    CHECK(rejects<std::invalid_argument>(
        [] { parse({"infer", "--model_path=/tmp/m", "--draft_kv_cache_dtype=fp8_e4m3"}); }));
    const auto blk = parse({"infer", "--speculative_rejection_method=block"});
    CHECK(blk.engine.speculative_rejection_method == "block");
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--speculative_rejection_method=fly"}); }));
    CHECK(rejects<std::invalid_argument>(
        [] { parse({"infer", "--model_path=/tmp/m", "--speculative_rejection_method=block"}); }));
    CHECK(rejects<std::invalid_argument>(
        [] { parse({"infer", "--enable_cuda_graph=true", "--cuda_graph_max_bs=16", "--cuda_graph_capture_sizes=[1,2]"}); }));
    CHECK(rejects<std::invalid_argument>(
        [] { parse({"infer", "--enable_cuda_graph=true", "--cuda_graph_capture_sizes=[0,1,2]"}); }));
    CHECK(rejects<std::invalid_argument>(
        [] { parse({"infer", "--enable_cuda_graph=true", "--cuda_graph_capture_sizes=[1,4,4]"}); }));
    CHECK(rejects<std::invalid_argument>(
        [] { parse({"infer", "--max_batch_size=16", "--enable_cuda_graph=true", "--cuda_graph_max_bs=32"}); }));
    CHECK(rejects<std::invalid_argument>(
        [] { parse({"infer", "--max_batch_size=8", "--enable_cuda_graph=true", "--cuda_graph_capture_sizes=[1,2,16]"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--master_port=0"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--handshake_timeout_ms=0"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--hbm_low_watermark=0.9", "--hbm_high_watermark=0.8"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--dram_high_watermark=1.2"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--max_demote_per_step=0"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--max_drop_per_step=0"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--role", "other"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--listen="}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--unknown", "value"}); }));

    // HiSparse 参数与拓扑 Fail-Fast 校验
    const auto hs = parse({"infer", "--role=decode", "--enable_hisparse=true", "--hisparse_host_pool_gb=250",
                           "--hisparse_hot_tokens_per_req=18432", "--page_size=16", "--num_speculative_tokens=7"});
    CHECK(hs.engine.enable_hisparse && hs.engine.hisparse_host_pool_gb == 250.0 &&
          hs.engine.hisparse_hot_tokens_per_req == 18432);
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--role=decode", "--enable_hisparse=true"}); }));
    CHECK(rejects<std::invalid_argument>(
        [] { parse({"infer", "--role=prefill", "--enable_hisparse=true", "--hisparse_host_pool_gb=64"}); }));
    CHECK(rejects<std::invalid_argument>(
        [] { parse({"infer", "--role=decode", "--hisparse_host_pool_gb=64"}); }));
    CHECK(rejects<std::invalid_argument>([] {
        parse({"infer", "--role=decode", "--enable_hisparse=true", "--hisparse_host_pool_gb=64", "--page_size=4",
               "--num_speculative_tokens=7"});
    }));
    CHECK(rejects<std::invalid_argument>([] {
        parse({"infer", "--role=decode", "--enable_hisparse=true", "--hisparse_host_pool_gb=64",
               "--hisparse_hot_tokens_per_req=65536"});
    }));

    // Fake PD（--kv_transfer_backend=fake）与 Dummy Weights（--load_format=dummy）校验与 Fail-Fast
    const auto fake_d = parse({"infer", "--role=decode", "--kv_transfer_backend=fake", "--load_format=dummy"});
    CHECK(fake_d.kv_transfer.backend == "fake" && fake_d.engine.load_format == "dummy");
    const auto fake_p = parse({"infer", "--role=prefill", "--kv_transfer_backend=fake", "--load_format=auto"});
    CHECK(fake_p.kv_transfer.backend == "fake" && fake_p.engine.load_format == "auto");
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--role=hybrid", "--kv_transfer_backend=fake"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--role=decode", "--load_format=invalid"}); }));
}

void register_group_fields(const char* config_path) {
    std::string address;
    std::vector<int> order;
    int count = 0;
    Options options;
    options.add_arg("request_io", "listen", address);
    options.add_arg("test", "order", order);
    options.add_env("LAOYAO_CONFIG_TEST_COUNT", count);
    const char* argv[] = {"infer", "--config", config_path, "--order=[2, 1]"};
    options.parse(4, argv);
    CHECK(address == "127.0.0.1:7001" && count == 7);
    CHECK(order == std::vector<int>{2, 1});
    CHECK(rejects<std::logic_error>([&] { options.add_arg("other", "count", count); }));
    const char* as_flag[] = {"infer", "--LAOYAO_CONFIG_TEST_COUNT", "8"};
    CHECK(rejects<std::invalid_argument>([&] { options.parse(3, as_flag); }));
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 3);
    parse_instance_args(argv[1], argv[2]);
    register_group_fields(argv[2]);
}
