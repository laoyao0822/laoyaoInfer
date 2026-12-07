#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace laoyao::infer {

class Options;

// Host DRAM 共享内存大页粒度；开启大页时走 Linux HugeTLB，禁止静默降级回常规 4 KiB 页。
enum class HugePageSize : std::size_t {
    None = 0,
    Size2MB = std::size_t{2} << 20,
    Size1GB = std::size_t{1} << 30,
};

// Engine 与多卡 Python GPU Worker 启动配置；model_path 非空时主程序拉起完整推理引擎，留空走轻量无 Engine 模式。
struct EngineArgs {
    std::string model_path = {};
    std::size_t page_size = 16;
    double gpu_memory_utilization = 0.85;
    std::size_t max_model_len = 0;   // 0 表示沿用模型 config.json 上限。
    std::size_t max_blocks = 0;      // 0 表示按显存利用率自动探测。
    double dram_kv_gb = 0.0;         // 0 表示不创建 L2 共享 DRAM 池。
    std::size_t dram_kv_blocks = 0;  // 0 表示不额外限制 L2 块数上限（与 dram_kv_gb 均为 0 时关闭 L2）。
    HugePageSize dram_kv_hugepage_size = HugePageSize::None;  // none / 2MB / 1GB。
    std::string dtype = {};         // 留空沿用模型默认精度。
    std::string cache_namespace = "default";
    std::string worker_python = "python3";
    std::string worker_module = "laoyao_infer.worker.worker_main";  // 仅通过环境变量 LAOYAO_WORKER_MODULE 覆盖。
    std::string master_addr = "127.0.0.1";
    int master_port = 29500;
    int handshake_timeout_ms = 600000;  // 10 min
    int shutdown_timeout_ms = 20000;    // 20 s

    bool operator==(const EngineArgs&) const = default;
};

inline void validate_engine_args(const EngineArgs& args) {
    if (args.page_size == 0) throw std::invalid_argument("engine.page_size must be positive");
    if (!std::isfinite(args.gpu_memory_utilization) || args.gpu_memory_utilization <= 0.0 ||
        args.gpu_memory_utilization > 1.0) {
        throw std::invalid_argument("engine.gpu_memory_utilization must be in (0, 1]");
    }
    if (!std::isfinite(args.dram_kv_gb) || args.dram_kv_gb < 0.0) {
        throw std::invalid_argument("engine.dram_kv_gb must be finite and non-negative");
    }
    if (args.cache_namespace.empty()) throw std::invalid_argument("engine.cache_namespace must not be empty");
    if (args.worker_python.empty()) throw std::invalid_argument("engine.worker_python must not be empty");
    if (args.worker_module.empty()) throw std::invalid_argument("engine.worker_module must not be empty");
    if (args.master_addr.empty()) throw std::invalid_argument("engine.master_addr must not be empty");
    if (args.master_port <= 0 || args.master_port > 65535) {
        throw std::invalid_argument("engine.master_port must be in [1, 65535]");
    }
    if (args.handshake_timeout_ms <= 0 || args.shutdown_timeout_ms <= 0) {
        throw std::invalid_argument("engine timeouts must be positive");
    }
}

void register_engine_args(Options& options, EngineArgs& args);

}  // namespace laoyao::infer
