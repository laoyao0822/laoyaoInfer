#include "runtime/instance_runtime.h"

#include <utility>

namespace laoyao::infer {

InstanceRuntime::InstanceRuntime(ServerArgs args, KVManager* kv_manager)
    : args_(std::move(args)),
      io_([this] { wakeup_.notify(); }),
      server_(io_),
      scheduler_(io_, args_.scheduler, args_.role, kv_manager) {}

InstanceRuntime::~InstanceRuntime() = default;

bool InstanceRuntime::start(int* bound_port) {
    return server_.start(args_.listen_address, bound_port);
}

void InstanceRuntime::run() {
    while (!wakeup_.stopped()) {
        wakeup_.clear();
        if (!scheduler_.step().has_value()) wakeup_.wait();
    }
    server_.stop();
    (void)scheduler_.step();
}

void InstanceRuntime::stop() {
    wakeup_.stop();
}

}  // namespace laoyao::infer
