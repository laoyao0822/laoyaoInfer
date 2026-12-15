#include "runtime/instance_runtime.h"

#include "engine/planner/cp_planner.h"
#include "engine/planner/cuda_graph_planner.h"
#include "engine/planner/ep_meta_planner.h"
#include "engine/planner/kv_delta_planner.h"
#include "engine/planner/kv_transfer_planner.h"
#include "kv_transfer/fake_transfer_coordinator.h"
#if defined(__unix__) || defined(__APPLE__)
#include "kv_transfer/ipc_transport_backend.h"
#include <unistd.h>
#endif

#include <chrono>
#include <stdexcept>
#include <utility>

namespace laoyao::infer {
namespace {

std::size_t resolve_domain_active_cap(const ServerArgs& args) {
    if (!args.engine.enable_cuda_graph) return args.scheduler.max_batch_size;
    return resolve_decode_capture_sizes(args.engine, args.scheduler.max_batch_size).back();
}

Engine::PlannerFactory resolve_planner_factory(const ServerArgs& args, Engine::PlannerFactory custom) {
    validate_cuda_graph_args(args.engine, args.scheduler.max_batch_size);
    const auto decode_tokens_per_req = 1 + args.engine.num_speculative_tokens;
    if (custom || (!args.engine.enable_cuda_graph && decode_tokens_per_req == 1)) return custom;
    std::vector<std::size_t> sizes;
    if (args.engine.enable_cuda_graph) {
        sizes = resolve_decode_capture_sizes(args.engine, args.scheduler.max_batch_size);
    }
    const bool enable_cg = args.engine.enable_cuda_graph;
    return [enable_cg, sizes = std::move(sizes), decode_tokens_per_req](const ParallelTopology& topo,
                                                                        PoolBindingTable bindings) {
        std::vector<std::unique_ptr<StepPlanner>> planners;
        if (topo.args().cp_size > 1) {
            planners.push_back(std::make_unique<CpPlanner>());
        }
        planners.push_back(std::make_unique<KvDeltaPlanner>(bindings));
        planners.push_back(std::make_unique<KvTransferPlanner>(std::move(bindings)));
        if (enable_cg) {
            planners.push_back(std::make_unique<CudaGraphPlanner>(CudaGraphPlannerConfig{sizes, decode_tokens_per_req}));
        }
        if (topo.lockstep_group_size() > 1) {
            planners.push_back(std::make_unique<EpMetaPlanner>(decode_tokens_per_req));
        }
        return planners;
    };
}

std::string resolve_advertise_address(const std::string& listen_address, int bound_port) {
    if (bound_port <= 0) return listen_address;
    const auto colon = listen_address.rfind(':');
    if (colon == std::string::npos) return listen_address;
    const auto host = listen_address.substr(0, colon);
    return (host == "0.0.0.0" || host.empty() ? "127.0.0.1" : host) + ":" + std::to_string(bound_port);
}

}  // namespace

InstanceRuntime::InstanceRuntime(ServerArgs args, KVManager* kv_manager)
    : args_(std::move(args)),
      io_([this] { wakeup_.notify(); }),
      server_(io_),
      monitor_(args_.parallel.dp_size, args_.monitor.enable_metrics),
      kv_manager_(kv_manager) {
    validate_runtime_topology(args_);
    validate_kv_manager_args(args_.kv_manager);
    validate_kv_transfer_args(args_.kv_transfer);
    if (args_.kv_transfer.backend == "fake" && kv_manager_) {
        fake_transfer_ = std::make_unique<FakeTransferCoordinator>(*kv_manager_, wakeup_callback());
    }
    SchedulerObserver* sch_obs = args_.monitor.enable_metrics ? &monitor_ : nullptr;
    scheduler_.emplace(io_, args_.scheduler, args_.role, kv_manager_, sch_obs, args_.parallel.dp_size,
                       args_.kv_manager.enable_watermark, transfer_coordinator(), args_.engine.num_speculative_tokens,
                       resolve_domain_active_cap(args_));
    sync_monitor();
}

InstanceRuntime::InstanceRuntime(ServerArgs args, std::unique_ptr<WorkerChannel> worker_channel,
                                 std::string cache_namespace, Engine::PlannerFactory planner_factory)
    : args_(std::move(args)),
      io_([this] { wakeup_.notify(); }),
      server_(io_),
      monitor_(args_.parallel.dp_size, args_.monitor.enable_metrics),
      engine_(std::make_unique<Engine>(ParallelTopology(args_.parallel), std::move(worker_channel),
                                       std::move(cache_namespace),
                                       resolve_planner_factory(args_, std::move(planner_factory)), &monitor_)) {
    validate_runtime_topology(args_);
    validate_kv_manager_args(args_.kv_manager);
    validate_kv_transfer_args(args_.kv_transfer);
    engine_->set_wakeup([this] {
        if (!engine_->worker_healthy()) monitor_.set_healthy(false);
        wakeup_.notify();
    });
}

InstanceRuntime::~InstanceRuntime() {
    monitor_.set_healthy(false);
    if (monitor_http_) monitor_http_->stop();
    if (transfer_manager_) transfer_manager_->begin_shutdown();
    server_.stop();
    transfer_manager_.reset();
    if (engine_) engine_->shutdown();
}

void InstanceRuntime::enable_kv_transfer(std::string instance_id, std::shared_ptr<TransportBackend> transport,
                                         TransferManagerConfig config, std::string transport_endpoint) {
    if (transfer_manager_) throw std::logic_error("TransferManager is already attached");
    if (!transport) throw std::invalid_argument("enable_kv_transfer requires non-null TransportBackend");
    if (transport_endpoint.empty()) transport_endpoint = instance_id;
    pending_transfer_ = PendingTransferSpec{
        .instance_id = std::move(instance_id),
        .transport = std::move(transport),
        .config = std::move(config),
        .transport_endpoint = std::move(transport_endpoint),
    };
}

void InstanceRuntime::attach_transfer_manager(std::unique_ptr<TransferManager> transfer) {
    if (!transfer) throw std::invalid_argument("attach_transfer_manager requires non-null TransferManager");
    transfer_manager_ = std::move(transfer);
    if (scheduler_) scheduler_->set_transfer_coordinator(transfer_manager_.get());
}

void InstanceRuntime::start_engine() {
    if (engine_ && !engine_->started()) {
        auto layout = engine_->start();
        const std::size_t swa_extra =
            args_.role == InstanceRole::Prefill ? std::size_t{0} : args_.engine.num_speculative_tokens;
        const bool use_mtp_decode = args_.engine.num_speculative_tokens > 0;
        for (auto& group : layout.groups) {
            group.configure_runtime(args_.kv_manager.kda_checkpoint_interval, args_.kv_manager.kda_decode_snapshot_mode,
                                    /*export_align=*/16, layout.page_size, swa_extra, use_mtp_decode);
        }
        if (args_.kv_manager.enable_watermark) {
            const WatermarkConfig wm{
                .hbm_high_watermark = args_.kv_manager.hbm_high_watermark,
                .hbm_low_watermark = args_.kv_manager.hbm_low_watermark,
                .dram_high_watermark = args_.kv_manager.dram_high_watermark,
                .dram_low_watermark = args_.kv_manager.dram_low_watermark,
                .max_demote_per_step = args_.kv_manager.max_demote_per_step,
                .max_drop_per_step = args_.kv_manager.max_drop_per_step,
            };
            layout.policy_factory = [wm] { return make_watermark_lru_policy(wm); };
        }
        KVObserver* kv_obs = args_.monitor.enable_metrics ? &monitor_ : nullptr;
        SchedulerObserver* sch_obs = args_.monitor.enable_metrics ? &monitor_ : nullptr;
        owned_kv_manager_ = std::make_unique<KVManager>(std::move(layout), kv_obs);
        kv_manager_ = owned_kv_manager_.get();
        if (pending_transfer_) {
            auto spec = std::move(*pending_transfer_);
            pending_transfer_.reset();
            auto peer_info = build_peer_transport_info(
                std::move(spec.instance_id), engine_->topology(), *kv_manager_, engine_->pool_bindings(),
                engine_->worker_plans(), engine_->group_specs(), std::move(spec.transport_endpoint),
                spec.config.direction, engine_->worker_transfer_metas());
            transfer_manager_ = std::make_unique<TransferManager>(
                *kv_manager_, std::move(peer_info), std::move(spec.transport), wakeup_callback(),
                std::move(spec.config));
        } else if (args_.kv_transfer.backend == "fake") {
            fake_transfer_ = std::make_unique<FakeTransferCoordinator>(*kv_manager_, wakeup_callback());
        } else if (!args_.kv_transfer.backend.empty()) {
#if defined(__unix__) || defined(__APPLE__)
            auto fds = engine_->take_transfer_fds();
            if (fds.empty()) {
                throw std::logic_error("kv_transfer.backend is set but WorkerChannel provided no transfer fds");
            }
            const auto dir = args_.kv_transfer.direction == "write" ? TransferDirection::RdmaWrite
                                                                    : TransferDirection::RdmaRead;
            std::string inst_id = args_.kv_transfer.instance_id;
            if (inst_id.empty()) {
                inst_id = std::string(role_name(args_.role)) + "-" + std::to_string(::getpid());
            }
            auto transport = std::make_shared<IpcTransportBackend>(std::move(fds));
            auto peer_info = build_peer_transport_info(
                inst_id, engine_->topology(), *kv_manager_, engine_->pool_bindings(), engine_->worker_plans(),
                engine_->group_specs(), inst_id, dir, engine_->worker_transfer_metas());
            TransferManagerConfig cfg{
                .advertise_address = args_.kv_transfer.advertise_address,
                .direction = dir,
                .export_ttl = std::chrono::milliseconds{args_.kv_transfer.export_ttl_ms},
                .rpc_timeout = std::chrono::milliseconds{args_.kv_transfer.rpc_timeout_ms},
            };
            transfer_manager_ = std::make_unique<TransferManager>(
                *kv_manager_, std::move(peer_info), std::move(transport), wakeup_callback(), std::move(cfg));
#else
            throw std::runtime_error("IpcTransportBackend requires a POSIX platform");
#endif
        }
        scheduler_.emplace(io_, args_.scheduler, args_.role, kv_manager_, sch_obs, args_.parallel.dp_size,
                           args_.kv_manager.enable_watermark, transfer_coordinator(),
                           args_.engine.num_speculative_tokens, resolve_domain_active_cap(args_));
        sync_monitor();
    }
}

bool InstanceRuntime::start(int* bound_port, int* monitor_bound_port) {
    if (monitor_bound_port) *monitor_bound_port = 0;
    start_engine();
    if (transfer_manager_ && !transfer_service_registered_) {
        server_.add_service(transfer_manager_->grpc_service());
        transfer_service_registered_ = true;
    }
    int actual_port = 0;
    if (!server_.start(args_.listen_address, &actual_port)) {
        if (engine_) engine_->shutdown();
        return false;
    }
    if (bound_port) *bound_port = actual_port;
    if (transfer_manager_) {
        transfer_manager_->set_advertise_address_if_empty(resolve_advertise_address(args_.listen_address, actual_port));
    }
    if (!args_.monitor.monitor_address.empty()) {
        auto http = std::make_unique<MonitorHttpServer>(monitor_);
        if (!http->start(args_.monitor.monitor_address, monitor_bound_port)) {
            if (transfer_manager_) transfer_manager_->begin_shutdown();
            server_.stop();
            if (engine_) engine_->shutdown();
            return false;
        }
        monitor_http_ = std::move(http);
    }
    return true;
}

bool InstanceRuntime::drain_engine_results() {
    if (!engine_ || !scheduler_) return false;
    bool progressed = false;
    while (auto result = engine_->poll_result()) {
        scheduler_->apply_result(std::move(*result));
        progressed = true;
    }
    if (scheduler_->in_flight_migration_count() == 0) transfer_drain_dispatched_ = false;
    return progressed;
}

bool InstanceRuntime::stop_if_unhealthy() {
    if (!engine_ || engine_->healthy()) return false;
    monitor_.set_healthy(false);
    (void)drain_engine_results();
    wakeup_.stop();
    return true;
}

bool InstanceRuntime::drive_once() {
    // 固定三阶段顺序：1. Engine 收口 -> 2. TransferManager 统一结算/响应远端 RPC -> 3. Scheduler 排班与新意图。
    bool progressed = drain_engine_results();
    if (stop_if_unhealthy()) return true;
    if (auto* coord = transfer_coordinator(); coord && coord->drive()) progressed = true;
    if (!scheduler_) return progressed;
    if (!engine_) return scheduler_->step(monitor_.domains()).has_value() || progressed;

    while (auto plan = scheduler_->step(monitor_.domains())) {
        engine_->submit(*plan, *kv_manager_);
        transfer_drain_dispatched_ = false;
        progressed = true;
        if (stop_if_unhealthy()) return true;
    }

    const auto finished = scheduler_->take_finished_request_ids();
    const bool need_transfer_drain = scheduler_->in_flight_step_count() == 0 &&
                                     scheduler_->in_flight_migration_count() > 0 && !transfer_drain_dispatched_;
    if (!finished.empty() || need_transfer_drain) {
        engine_->submit_cleanup(next_cleanup_step_id_++, finished);
        if (need_transfer_drain) transfer_drain_dispatched_ = true;
        progressed = true;
    }
    return progressed;
}

void InstanceRuntime::sync_monitor() {
    if (scheduler_) monitor_.update_scheduler_load(scheduler_->load());
    if (kv_manager_) {
        const auto striped_groups = kv_manager_->striped_pool_groups();
        monitor_.update_kv_load(kv_manager_->capacities(/*include_reclaimable=*/true), kv_manager_->pool_metas(),
                                striped_groups);
    }
    if (engine_) monitor_.update_engine_load(engine_->healthy(), engine_->in_flight_count());
    monitor_.publish();
}

void InstanceRuntime::run() {
    if (engine_ && !engine_->started()) {
        throw std::logic_error("InstanceRuntime::start() must succeed before run()");
    }
    while (!wakeup_.stopped()) {
        wakeup_.clear();
        const bool progressed = drive_once();
        sync_monitor();
        if (!progressed) {
            if (transfer_manager_) {
                if (const auto deadline = transfer_manager_->next_deadline()) {
                    wakeup_.wait_until(*deadline);
                    continue;
                }
            }
            wakeup_.wait();
        }
    }
    monitor_.set_healthy(false);
    sync_monitor();
    if (transfer_manager_) transfer_manager_->begin_shutdown();
    server_.stop();
    transfer_manager_.reset();
    if (engine_) {
        (void)drain_engine_results();
        engine_->shutdown();
    } else if (scheduler_) {
        (void)scheduler_->step(monitor_.domains());
    }
    sync_monitor();
    if (monitor_http_) monitor_http_->stop();
}

void InstanceRuntime::stop() {
    monitor_.set_healthy(false);
    wakeup_.stop();
}

}  // namespace laoyao::infer
