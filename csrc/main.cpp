#include "config/server_args.h"
#include "runtime/instance_runtime.h"

#include <atomic>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>

#if defined(__unix__) || defined(__APPLE__)
#include "engine/worker_channel/ipc_worker_channel.h"

#include <csignal>
#include <pthread.h>
#endif

namespace {

#if defined(__unix__) || defined(__APPLE__)
// 在启动任何子线程前屏蔽终止信号，交由专用线程同步等待后安全唤醒运行时停机。
class SignalWatcher {
public:
    explicit SignalWatcher(laoyao::infer::InstanceRuntime& runtime) : runtime_(runtime) {
        sigemptyset(&signals_);
        sigaddset(&signals_, SIGINT);
        sigaddset(&signals_, SIGTERM);
        pthread_sigmask(SIG_BLOCK, &signals_, nullptr);
    }

    void start() {
        thread_ = std::thread([this] {
            int sig = 0;
            if (sigwait(&signals_, &sig) == 0) runtime_.stop();
            done_.store(true, std::memory_order_release);
        });
    }

    ~SignalWatcher() {
        if (!thread_.joinable()) return;
        if (!done_.load(std::memory_order_acquire)) pthread_kill(thread_.native_handle(), SIGTERM);
        thread_.join();
    }

private:
    laoyao::infer::InstanceRuntime& runtime_;
    sigset_t signals_{};
    std::atomic<bool> done_{false};
    std::thread thread_;
};
#endif

}  // namespace

int main(int argc, char** argv) {
    using namespace laoyao::infer;

    try {
        const auto args = ServerArgs::parse(argc, argv);
        std::unique_ptr<InstanceRuntime> runtime;
        if (args.engine.model_path.empty()) {
            runtime = std::make_unique<InstanceRuntime>(args);
        } else {
#if defined(__unix__) || defined(__APPLE__)
            auto channel = std::make_unique<IpcWorkerChannel>(build_worker_launch_config(args));
            runtime = std::make_unique<InstanceRuntime>(args, std::move(channel), args.engine.cache_namespace);
#else
            throw std::runtime_error("IpcWorkerChannel requires a POSIX platform");
#endif
        }
#if defined(__unix__) || defined(__APPLE__)
        SignalWatcher signals(*runtime);
#endif
        int grpc_port = 0;
        int monitor_port = 0;
        if (!runtime->start(&grpc_port, &monitor_port)) {
            std::cerr << "Failed to start server on " << args.listen_address << '\n';
            return EXIT_FAILURE;
        }
        std::clog << "laoyao-infer ready: listen=" << args.listen_address << " (port=" << grpc_port << ")";
        if (monitor_port > 0) std::clog << " monitor_port=" << monitor_port;
        if (!args.engine.model_path.empty()) {
            std::clog << " model=" << args.engine.model_path << " dp=" << args.parallel.dp_size
                      << " tp=" << args.parallel.tp_size << " ep=" << args.parallel.ep_size
                      << " kda_tp=" << args.parallel.resolved_kda_tp_size();
            if (args.parallel.cp_size > 1) std::clog << " cp=" << args.parallel.cp_size;
            if (args.engine.kv_cache_dtype != "auto") std::clog << " kv=" << args.engine.kv_cache_dtype;
            if (args.engine.indexer_kv_dtype != "auto") std::clog << " idx=" << args.engine.indexer_kv_dtype;
            if (args.engine.linear_state_dtype != "auto") std::clog << " state=" << args.engine.linear_state_dtype;
            if (args.engine.draft_kv_cache_dtype != "auto") std::clog << " draft_kv=" << args.engine.draft_kv_cache_dtype;
            if (args.engine.load_format != "auto") std::clog << " load_format=" << args.engine.load_format;
            if (!args.kv_transfer.backend.empty()) std::clog << " kv_transfer=" << args.kv_transfer.backend;
        }
        std::clog << std::endl;
#if defined(__unix__) || defined(__APPLE__)
        signals.start();
#endif
        runtime->run();
        if (runtime->engine()) {
            if (const auto err = runtime->engine()->error()) {
                std::cerr << "laoyao-infer: " << *err << '\n';
                return EXIT_FAILURE;
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "laoyao-infer: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
