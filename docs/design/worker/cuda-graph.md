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
| **通用输入 / 输出** | `worker/cuda_graph_runner.py` | 按最大 bucket `max_cg_bs` 预分配 1 份持久缓冲（小 bucket 复用前缀切片 `[:bs]`）：`input_ids`、`positions`、`req_slots`、`seq_lens`、`cu_seqlens_q`、`slot_valid_mask`、`is_padding`（透传给 `laoyao_ops.moe_topk_routing` 跳过无效路由）、输出 `hidden_states` / `aux_hidden_states` 及统一 MTP 单图输出 `packed_out [max_bs, 2 + Q]` |
| **算子私有元数据** | 各 `AttentionBackend`（`attention/`） | 各架构自有的固定元数据 Tensor（如 MLA 的 `block_table` / `slot_mapping`、HiSparse 的 `tok_req_slots` / `out_phys_topk`、KDA 的 `in/out_state_indices` 或跨 DP `cg_local_meta`），均在**图内**由 GPU 直接派生 |

- **槽 0 安全 Padding**：实际请求数 `raw_bs` 补齐到 bucket `bs` 时，末尾 `bs - raw_bs` 个 padding 位的 `req_slot` 置为 `0`（指向各 `AttentionBackend` 与 `RequestSlots` 预留的 dummy 物理槽 `0`），图内直接据此推导 `active = req_slots > 0`、`slot_valid_mask = False`、`seq_lens = 0` 与 `is_padding = True`，彻底防止越界或污染真实请求与 MoE 路由。

## 统一单图 Decode（MTP 全流程单图融合与稳态零发射）

启用投机解码（如 DSpark）时，`CudaGraphRunner` 将整步 Decode 收敛为**每 bucket 单张 `CUDAGraph`**（消除 Target 与 Draft 之间的全部步内 eager 微算子与可分页 H2D 气泡）：

- **Stage 0（图内输入与后端元数据派生）**：图内直接从 `req_slots[:bs]` 查表 `RequestSlots` 派生 `input_ids` / `positions` / `seq_lens` / `slot_valid_mask` / `is_padding`，并调用各 `AttentionBackend.derive_graph_metadata()` 刷新页表与状态索引；
- **Stage 1（Target 前向）**：执行完整模型层并顺路采集 `aux_hidden_states`，随后调用 `post_graph_target()` 清零一次性跨 DP COW 标志；
- **Stage 2（Verify + 统一采样 + 图内副流分叉）**：执行 `compute_logits` 与核内按行自动区分 Greedy / 随机采样的 `dspark_rejection_sample`、原地推进 `gpu_seq_len` / `last_sampled_token` 并填充静态 `packed_out[:bs]`；随即在图内分叉 `_kda_stream`（69 层 `kda_recoverssm_commit`）与 `_d2h_stream`（HiSparse GPU UVA 镜像）；
- **Stage 3（Draft 三阶段与副流汇合）**：主线直接消费 `aux_hidden_states` 完成 Context-KV 写入、5 层 SWA 前向、共享 `lm_head` 与 7 步 Markov 并原地写回 `draft_tokens` / `num_draft_tokens` / `draft_logits`；结束捕图前通过 `wait_event` 将已提前完成的 `_kda_stream` 与 `_d2h_stream` 汇回主流（关键路径零新增延迟，且图完即全量落盘）。
- **稳态 `req_slots` 脏跳过与锁页环形缓冲**：`replay_mtp_decode()` 持有 4 槽锁页 `req_slots` 环形缓冲与 `(bs, tuple(req_slots_cpu))` 缓存；当稳态连续步请求集合不变时，回放前**零 H2D 拷贝、零 staging kernel**，直接触发单次 `graph.replay()`（Dummy 步以全 0 `req_slots` 复用同一张单图，天然参与 EP 与跨 DP KDA 提交）。

## `AttentionBackend` 轻量 Graph 钩子

为保证 `models/` 零感知 CUDA Graph，仅在 `AttentionBackend` 基类预留轻量钩子（未开启 Graph 时完全不调用）：

1. **`init_cuda_graph_state(max_bs, q_per_req)`**：捕获前一次性分配本后端私有的最大尺寸固定地址元数据 Tensor；
2. **`prepare_metadata_for_capture(bs, static_batch)`**：为指定 bucket `bs` 绑定前缀切片视图用于捕获；
3. **`derive_graph_metadata(bs, static_batch)`**：在 `torch.cuda.graph(...)` **内部**纯 GPU 派生本步 `slot_mapping`、`block_table` 与 KDA 状态索引；
4. **`post_graph_target(static_batch)` / `prepare_replay_host_state(bs, req_slots_cpu)`**：可选图内后清理与罕见首步一次性宿主状态处理（稳态步零开销）。[Attention 与显存池自治](attention-cache.md)

## 捕获策略与护栏

- **降序捕获 + 共享 `graph_pool` + `gc.freeze()`**：按 `decode_capture_sizes` 从大到小依次捕获，全程包在 `freeze_gc()` 内防 GC 干扰，全部共享同一 `torch.cuda.graph_pool_handle()` 与专用 `graph_stream`（大 bucket 先占住峰值临时激活显存，小 bucket 全部复用）；捕获前先执行 2 次 warmup，各后端与 `RequestSlots` 用槽 `0` 哨兵隔离确保不污染真实槽位；Worker 初始化完毕进入稳态循环前执行 `gc.collect(); gc.freeze()` 冻结常驻对象，消除数十 ms 级 GC 尾延迟。
- **启动与停机顺序**：`HandshakeProbe` 摸底时计入 Graph 峰值临时工作区余量 → `InitKV` 建完真实 KV/State 池后、**发回 `InitAck` 之前**完成全部 Graph 捕获；停机时 `ModelRunner.close()` 必须**先销毁全部 `CUDAGraph` 再释放 EP 缓冲、KV 池与销毁 NCCL 进程组**，避免关停死锁。
- **零隐式同步与 Fail-Fast**：回放热路径严禁任何 Host-Device 同步（需通过 `torch.cuda.set_sync_debug_mode("error")` 验证）；未启用 Graph 收到 `GraphMode.FULL`、命中未捕获 bucket 或后端未实现 Graph 钩子时立即失败，禁止静默降级。[Python GPU Worker 总览](gpu-worker.md) · [Plan 翻译与同步执行](plan-execution.md)
