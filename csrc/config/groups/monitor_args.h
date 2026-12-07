#pragma once

#include <string>

namespace laoyao::infer {

class Options;

// 实例运行态监控配置：留空 monitor_address 不启动旁路 HTTP 线程；关闭 enable_metrics 时 /health 与 /load 仍常开。
struct MonitorArgs {
    std::string monitor_address = {};
    bool enable_metrics = true;

    bool operator==(const MonitorArgs&) const = default;
};

void register_monitor_args(Options& options, MonitorArgs& args);

}  // namespace laoyao::infer
