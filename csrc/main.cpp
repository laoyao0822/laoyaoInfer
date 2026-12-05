#include "config/server_args.h"
#include "runtime/instance_runtime.h"

#include <atomic>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <thread>

#if defined(__unix__) || defined(__APPLE__)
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
        InstanceRuntime runtime(args);
#if defined(__unix__) || defined(__APPLE__)
        SignalWatcher signals(runtime);
#endif
        if (!runtime.start()) {
            std::cerr << "Failed to listen on " << args.listen_address << '\n';
            return EXIT_FAILURE;
        }
#if defined(__unix__) || defined(__APPLE__)
        signals.start();
#endif
        runtime.run();
    } catch (const std::exception& error) {
        std::cerr << "laoyao-infer: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
