#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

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
    std::size_t max_model_len = 0;                 // 0 表示沿用模型 config.json 上限。
    std::size_t max_blocks = 0;                    // 0 表示按显存利用率自动探测。
    std::size_t linear_state_slots = 0;            // 0 表示自动切分；>0 显式指定线性状态池（如 KDA）槽位数。
    double linear_state_memory_fraction = 0.25;    // 自动切分且开启快照时，线性状态池在可用 KV HBM 中的占比 (0, 1)。
    double dram_kv_gb = 0.0;         // 0 表示不创建 L2 共享 DRAM 池。
    std::size_t dram_kv_blocks = 0;  // 0 表示不额外限制 L2 块数上限（与 dram_kv_gb 均为 0 时关闭 L2）。
    HugePageSize dram_kv_hugepage_size = HugePageSize::None;  // none / 2MB / 1GB。
    bool enable_hisparse = false;                             // 开启 HiSparse：MLA_KV 驻留 NUMA-local HostDRAM 主池，Indexer_K 常驻 HBM。
    double hisparse_host_pool_gb = 0.0;                       // HiSparse 单 DP 域 HostDRAM 主池容量（GiB，开启时须 > 0）。
    std::size_t hisparse_hot_tokens_per_req = 0;              // 0 按 (max_decode_query_len + 1) * index_topk 自动推导；上限 32768。
    bool enable_cuda_graph = false;                           // 默认关闭（零开销）；开启后挂载 CudaGraphPlanner。
    std::size_t cuda_graph_max_bs = 0;                        // 0 表示沿用 scheduler.max_batch_size 自动解析档位。
    std::vector<std::size_t> cuda_graph_capture_sizes = {};   // 显式指定严格递增正整数采集列表（与 cuda_graph_max_bs 互斥）。
    std::string dtype = {};                                   // 留空沿用模型默认精度。
    std::string load_format = "auto";                         // auto（加载 safetensors）| dummy（仅读 config.json 并在 GPU 随机初始化）。
    std::string kv_cache_dtype = "auto";                      // auto / bf16 / fp8_e4m3 / fp8_ds_mla（主 Attention KV）。
    std::string indexer_kv_dtype = "auto";                    // auto / fp8_e4m3 / mxfp4（DSA Indexer KV）。
    std::string linear_state_dtype = "auto";                  // auto / bf16 / fp32（KDA 等线性状态 ssm_state）。
    std::string draft_kv_cache_dtype = "auto";                // auto / bf16 / fp8_e4m3（Draft/MTP SWA KV）。
    std::string proj_fp8 = "none";                            // none / mxfp8（Blackwell SM100+ 稠密投影在线 MXFP8 量化）。
    std::string speculative_model_path = {};                  // 留空关闭 MTP/投机解码；非空时加载指定 Draft 权重。
    std::size_t num_speculative_tokens = 0;                   // 0 表示关闭；开启时单步最大验证宽度为 1 + K。
    std::string speculative_rejection_method = "strict";      // strict（Leviathan 2023）| block（Sun 2024 联合前缀块验证）。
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
    if (!std::isfinite(args.linear_state_memory_fraction) || args.linear_state_memory_fraction <= 0.0 ||
        args.linear_state_memory_fraction >= 1.0) {
        throw std::invalid_argument("engine.linear_state_memory_fraction must be in (0, 1)");
    }
    if (!std::isfinite(args.dram_kv_gb) || args.dram_kv_gb < 0.0) {
        throw std::invalid_argument("engine.dram_kv_gb must be finite and non-negative");
    }
    if (!std::isfinite(args.hisparse_host_pool_gb) || args.hisparse_host_pool_gb < 0.0) {
        throw std::invalid_argument("engine.hisparse_host_pool_gb must be finite and non-negative");
    }
    if (args.enable_hisparse) {
        if (args.hisparse_host_pool_gb <= 0.0) {
            throw std::invalid_argument("engine.hisparse_host_pool_gb must be positive when enable_hisparse is true");
        }
        if (args.hisparse_hot_tokens_per_req > 32768) {
            throw std::invalid_argument("engine.hisparse_hot_tokens_per_req must not exceed 32768");
        }
        const std::size_t max_q = 1 + args.num_speculative_tokens;
        if (args.page_size < max_q) {
            throw std::invalid_argument(
                "engine.page_size must be >= 1 + num_speculative_tokens when enable_hisparse is true");
        }
    } else if (args.hisparse_host_pool_gb > 0.0 || args.hisparse_hot_tokens_per_req > 0) {
        throw std::invalid_argument(
            "engine.hisparse_host_pool_gb / hisparse_hot_tokens_per_req require enable_hisparse=true");
    }
    if (!args.speculative_model_path.empty() && args.num_speculative_tokens == 0) {
        throw std::invalid_argument("engine.num_speculative_tokens must be positive when speculative_model_path is set");
    }
    if (!args.model_path.empty() && args.num_speculative_tokens > 0 && args.speculative_model_path.empty()) {
        throw std::invalid_argument("engine.speculative_model_path must be set when num_speculative_tokens > 0");
    }
    if (args.load_format != "auto" && args.load_format != "dummy") {
        throw std::invalid_argument("engine.load_format must be auto or dummy");
    }
    if (args.kv_cache_dtype != "auto" && args.kv_cache_dtype != "bf16" && args.kv_cache_dtype != "fp8_e4m3" &&
        args.kv_cache_dtype != "fp8_ds_mla") {
        throw std::invalid_argument("engine.kv_cache_dtype must be auto, bf16, fp8_e4m3, or fp8_ds_mla");
    }
    if (args.indexer_kv_dtype != "auto" && args.indexer_kv_dtype != "fp8_e4m3" && args.indexer_kv_dtype != "mxfp4") {
        throw std::invalid_argument("engine.indexer_kv_dtype must be auto, fp8_e4m3, or mxfp4");
    }
    if (args.linear_state_dtype != "auto" && args.linear_state_dtype != "bf16" && args.linear_state_dtype != "fp32") {
        throw std::invalid_argument("engine.linear_state_dtype must be auto, bf16, or fp32");
    }
    if (args.draft_kv_cache_dtype != "auto" && args.draft_kv_cache_dtype != "bf16" &&
        args.draft_kv_cache_dtype != "fp8_e4m3") {
        throw std::invalid_argument("engine.draft_kv_cache_dtype must be auto, bf16, or fp8_e4m3");
    }
    if (args.draft_kv_cache_dtype != "auto" && !args.model_path.empty() && args.speculative_model_path.empty()) {
        throw std::invalid_argument("engine.speculative_model_path must be set when draft_kv_cache_dtype is not auto");
    }
    if (args.proj_fp8 != "none" && args.proj_fp8 != "mxfp8") {
        throw std::invalid_argument("engine.proj_fp8 must be none or mxfp8");
    }
    if (args.speculative_rejection_method != "strict" && args.speculative_rejection_method != "block") {
        throw std::invalid_argument("engine.speculative_rejection_method must be strict or block");
    }
    if (args.speculative_rejection_method != "strict" && !args.model_path.empty() &&
        args.speculative_model_path.empty()) {
        throw std::invalid_argument(
            "engine.speculative_model_path must be set when speculative_rejection_method is not strict");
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
    if (!args.cuda_graph_capture_sizes.empty() && args.cuda_graph_max_bs > 0) {
        throw std::invalid_argument("engine.cuda_graph_capture_sizes and engine.cuda_graph_max_bs are mutually exclusive");
    }
    std::size_t prev_bs = 0;
    for (const std::size_t bs : args.cuda_graph_capture_sizes) {
        if (bs == 0 || bs <= prev_bs) {
            throw std::invalid_argument("engine.cuda_graph_capture_sizes must be strictly increasing positive integers");
        }
        prev_bs = bs;
    }
}

inline void validate_cuda_graph_args(const EngineArgs& engine, std::size_t max_batch_size) {
    validate_engine_args(engine);
    if (!engine.enable_cuda_graph) return;
    if (max_batch_size == 0) {
        throw std::invalid_argument("scheduler.max_batch_size must be positive when enable_cuda_graph is true");
    }
    if (engine.cuda_graph_max_bs > max_batch_size) {
        throw std::invalid_argument("engine.cuda_graph_max_bs must not exceed scheduler.max_batch_size");
    }
    if (!engine.cuda_graph_capture_sizes.empty() && engine.cuda_graph_capture_sizes.back() > max_batch_size) {
        throw std::invalid_argument("engine.cuda_graph_capture_sizes max entry must not exceed scheduler.max_batch_size");
    }
}

void register_engine_args(Options& options, EngineArgs& args);

}  // namespace laoyao::infer
