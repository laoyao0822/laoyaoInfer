#include "config/groups/engine_args.h"
#include "config/options.h"

namespace YAML {

template <>
struct convert<laoyao::infer::HugePageSize> {
    static bool decode(const Node& node, laoyao::infer::HugePageSize& value) {
        using Size = laoyao::infer::HugePageSize;
        if (!node.IsScalar()) return false;
        const auto& s = node.Scalar();
        if (s == "none") value = Size::None;
        else if (s == "2MB") value = Size::Size2MB;
        else if (s == "1GB") value = Size::Size1GB;
        else return false;
        return true;
    }
};

}  // namespace YAML

namespace laoyao::infer {

void register_engine_args(Options& options, EngineArgs& args) {
    options.add_arg("engine", "model_path", args.model_path);
    options.add_arg("engine", "page_size", args.page_size);
    options.add_arg("engine", "gpu_memory_utilization", args.gpu_memory_utilization);
    options.add_arg("engine", "max_model_len", args.max_model_len);
    options.add_arg("engine", "max_blocks", args.max_blocks);
    options.add_arg("engine", "linear_state_slots", args.linear_state_slots);
    options.add_arg("engine", "linear_state_memory_fraction", args.linear_state_memory_fraction);
    options.add_arg("engine", "dram_kv_gb", args.dram_kv_gb);
    options.add_arg("engine", "dram_kv_blocks", args.dram_kv_blocks);
    options.add_arg("engine", "dram_kv_hugepage_size", args.dram_kv_hugepage_size);
    options.add_arg("engine", "enable_hisparse", args.enable_hisparse);
    options.add_arg("engine", "hisparse_host_pool_gb", args.hisparse_host_pool_gb);
    options.add_arg("engine", "hisparse_hot_tokens_per_req", args.hisparse_hot_tokens_per_req);
    options.add_arg("engine", "enable_cuda_graph", args.enable_cuda_graph);
    options.add_arg("engine", "cuda_graph_max_bs", args.cuda_graph_max_bs);
    options.add_arg("engine", "cuda_graph_capture_sizes", args.cuda_graph_capture_sizes);
    options.add_arg("engine", "dtype", args.dtype);
    options.add_arg("engine", "load_format", args.load_format);
    options.add_arg("engine", "kv_cache_dtype", args.kv_cache_dtype);
    options.add_arg("engine", "indexer_kv_dtype", args.indexer_kv_dtype);
    options.add_arg("engine", "linear_state_dtype", args.linear_state_dtype);
    options.add_arg("engine", "draft_kv_cache_dtype", args.draft_kv_cache_dtype);
    options.add_arg("engine", "proj_fp8", args.proj_fp8);
    options.add_arg("engine", "speculative_model_path", args.speculative_model_path);
    options.add_arg("engine", "num_speculative_tokens", args.num_speculative_tokens);
    options.add_arg("engine", "speculative_rejection_method", args.speculative_rejection_method);
    options.add_arg("engine", "cache_namespace", args.cache_namespace);
    options.add_arg("engine", "worker_python", args.worker_python);
    options.add_env("LAOYAO_WORKER_MODULE", args.worker_module);
    options.add_arg("engine", "master_addr", args.master_addr);
    options.add_arg("engine", "master_port", args.master_port);
    options.add_arg("engine", "handshake_timeout_ms", args.handshake_timeout_ms);
    options.add_arg("engine", "shutdown_timeout_ms", args.shutdown_timeout_ms);
}

}  // namespace laoyao::infer
