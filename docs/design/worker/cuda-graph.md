# CUDA Graph 设计

> **这篇文档讲什么**：如何将纯 Decode 前向捕获为 Full CUDA Graph 以消除高频 Python launch 开销，以及如何通过控制面预计算与两域静态缓冲隔离保持 `models/` 零侵入。  
> **核心设计**：由可选 C++ [CudaGraphPlanner](../engine/cuda-graph-planner.md) 全局统一决定走 `Eager` 还是 `Full(padded_bs)`，Worker 侧零协商；静态缓冲区严格分成通用输入/输出（`CudaGraphRunner`）与算子私有元数据（各 `AttentionBackend`）两域；**仅做纯 Decode Full CUDA Graph，不引入 Piecewise/Breakable 分段，严禁 `torch.compile`**。

## 控制面定 Bucket（零 Worker 协商）

- 启动期按配置约定严格递增的待捕获 `decode_capture_sizes`（如 `[1, 2, 4, 8, 12, 16, 24, 32, ...]`）。
- 运行期由可选挂载的 C++ `CudaGraphPlanner`（`PlannerPhase::ExecutionMeta`）掌握全卡视图，直接决定本步走 `Eager` 或 `Full(padded_tokens, padded_bs)`，以 `std::optional<GraphStepMeta>` 写入每个计算 rank 的 `ExecutionPlan`（[CudaGraphPlanner](../engine/cuda-graph-planner.md)）。
- 所有 TP / EP / DP（含空闲 `Dummy`）rank 拿到严格一致的执行决策，彻底省掉每步一次跨卡 `all_reduce` 协商。

## 两域静态缓冲与 Padding 安全约定

CUDA Graph 捕获后所有绑定 Tensor 的 GPU 地址不可改变，回放前只能原地 `copy_` 覆写内容：

| 归属域 | 负责人 | 固定地址缓冲内容 |
| --- | --- | --- |
| **通用输入 / 输出** | `worker/cuda_graph_runner.py` | 按最大 bucket `max_cg_bs` 预分配 1 份持久缓冲（小 bucket 复用前缀切片 `[:bs]`）：`input_ids`、`positions`、`req_slots`、`seq_lens`、`cu_seqlens_q`、`is_padding`（透传给 `laoyao_ops.moe_topk_routing` 跳过无效路由）与输出 `hidden_states` |
| **算子私有元数据** | 各 `AttentionBackend`（`attention/`） | 各架构自有的固定元数据 Tensor（如 Full/MLA 的 `block_table` + 写入偏移；KDA 的 `in/out_state_indices` + `has_initial_state`） |

- **槽 0 安全 Padding**：实际请求数 `raw_bs` 补齐到 bucket `bs` 时，末尾 `bs - raw_bs` 个 padding 位的 `req_slot`、`positions`、`seq_lens` 显式清零（指向各 `AttentionBackend` 预留的 dummy 物理槽 0）并置 `is_padding = True`，防止越界或污染真实请求与 MoE 路由；回放后切片 `hidden_states[:raw_bs]` 送入 `lm_head` 与 `Sampler`。

## `AttentionBackend` 3 个轻量 Graph 钩子

为保证 `models/` 零感知 CUDA Graph，仅在 `AttentionBackend` 基类预留 3 个钩子（未开启 Graph 时完全不调用）：

1. **`init_cuda_graph_state(max_bs)`**：捕获前一次性分配本后端私有的最大尺寸固定地址元数据 Tensor；
2. **`prepare_metadata_for_capture(bs, static_batch)`**：为指定 bucket `bs` 绑定前缀切片视图用于捕获；
3. **`prepare_metadata_for_replay(bs, raw_bs, step_batch)`**：每次 `graph.replay()` 前原地刷新前 `raw_bs` 行真实元数据，并将末尾 padding 行置为槽 `0` / `False` 哨兵。[Attention 与显存池自治](attention-cache.md)

## 捕获策略、护栏与分步实施

- **降序捕获 + 共享 `graph_pool`**：按 `decode_capture_sizes` 从大到小依次捕获，全程包在 `freeze_gc()` 防 GC 卸载 Triton 核，全部共享同一 `torch.cuda.graph_pool_handle()` 与专用 `graph_stream`（大 bucket 先占住峰值临时激活显存，小 bucket 全部复用）；捕获前先执行 2 次 warmup 并清理槽 0 脏状态。
- **启动与停机顺序**：`HandshakeProbe` 摸底时预留 Graph 显存余量 → `InitKV` 建完真实 KV/State 池后、**发回 `InitAck` 之前**完成全部 Graph 捕获；停机时 `ModelRunner.close()` 必须**先销毁全部 `CUDAGraph` 再释放 KV 池与销毁 NCCL 进程组**，避免关停死锁。
- **分步落地**：
  1. **Step 1（已完成规划与先行落地）**：C++ 控制面 `GraphStepMeta` + C++/Python `wire_codec` + `CudaGraphPlanner`（[CudaGraphPlanner](../engine/cuda-graph-planner.md)）；
  2. **Step 2（待 `laoyaoOps` DSA 算子就绪后接入）**：Python `CudaGraphRunner`、`AttentionBackend` 3 钩子实现、`ForwardContext.is_padding` 透传与零 host sync（`set_sync_debug_mode("error")`）全链路验证。[Python GPU Worker 总览](gpu-worker.md) · [Plan 翻译与同步执行](plan-execution.md)
