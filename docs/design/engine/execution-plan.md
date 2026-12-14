# ExecutionPlan 与 WorkerChannel

> **这篇文档讲什么**：`Engine` 与各 rank Python Worker 之间的握手/增量执行协议、按 rank 块表差量翻译规则，以及跨进程通道边界。  
> **核心设计**：首次入场发全量初态、续步只发新增物理页增量、退场发排序后的清理列表，避免每步重复拷贝完整块表；传输层通过 `WorkerChannel` 抽象隔离单测内存通道、单机 SHM/UDS 与跨机 TCP。

## 协议消息（`csrc/engine/types/` 与 `csrc/engine/plan/`）

`types/` 存放跨子模块共享的握手与块表增量值类型（`worker_handshake.h`、`kv_delta.h`），`plan/` 仅放单步执行计划与回包（`execution_plan.h`）：[Engine 总览](engine.md)

| 阶段 | 方向 | 消息 | 核心字段 |
| --- | --- | --- | --- |
| **启动握手** | Worker → Engine | `WorkerSpec` | `rank`、本 rank 缓存组规格（Full / SWA / KDA 及页长）、各 `LocalPoolSpec`（`local_pool_id`、`available_blocks`、`group_indices`、`PoolTier`、`tp_shared`、`shard_size`、`bytes_per_block`） |
| | Engine → Worker | `KVInitPlan` | 各 `LocalPoolAllocation`（`local_pool_id`、`num_blocks`、`PoolTier`、`bytes_per_block`、`shm_fd_index`）及实例 `cache_namespace`；存在真实 `HostDRAM` 池时，经 `AF_UNIX` `SCM_RIGHTS` 随帧附带对应 `memfd` 文件描述符（[GPU / 共享 DRAM 物理池](../worker/kv-pool.md)） |
| **单步执行** | Engine → Worker | `ExecutionPlan` | `step_id`、`rank`、类型（Prefill / Decode / Cleanup / Dummy）、`new_requests`（首次全量）、`cached_requests`（续步增量）、`finished_request_ids`（排序清理列表）、`transfers: vector<KVTransferOp>`（承载 L2↔L1 搬运，无搬运时为空零开销）、`graph_meta: optional<GraphStepMeta>`（未挂载 `CudaGraphPlanner` 时为 `nullopt`）、`ep_meta: optional<EpStepMeta>`（`padded_tokens` + `is_decode`，由 `EpMetaPlanner` 私有填充，未挂载时为 `nullopt`）与 `cp_meta: optional<CpStepMeta>`（纯标量 `active_cp_size` + `padded_local_tokens`，由 `CpPlanner` 私有填充，未挂载或非 Prefill 步为 `nullopt`，见 [PCP 设计](../worker/pcp.md)） |
| | Worker → Engine | `WorkerOutput` | `rank`、可选 `step_id: optional<uint64_t>` 与 `completed_transfers: vector<TransferResult>`：`step_id` 有值时仅由各 DP 域 `output_rank(dp)` 回传每条请求的 `confirmed_end`、采样/MTP 新 token 与失败标记（并顺路搭车已落盘搬运）；`step_id` 为空时为纯搬运回执（`items` 必须为空、`completed_transfers` 非空），由非 `output_rank` 在分片搬运落盘后或各 rank 空轮 `submit_cleanup` 排空时异步发送 |

## 按 rank 块表增量与规划流水线（`KvDeltaPlanner`）

`KVManager` 仅在 `RequestKV` 中维护权威当前块表，不跟踪各 rank 同步进度；`StepPlanPipeline`（`csrc/engine/planner/`）按三阶段顺序调用已挂载的 `StepPlanner`，由 `KvDeltaPlanner` 提取 KV 增量、`KvTransferPlanner` 翻译本地池间搬运、可选 `CudaGraphPlanner` 决策执行形态，最终冻结为每 rank 的 `ExecutionPlan`：[StepPlanPipeline](step-plan-pipeline.md) · [KvDeltaPlanner](kv-delta-planner.md) · [KvTransferPlanner](kv-transfer-planner.md) · [CudaGraphPlanner](cuda-graph-planner.md) · [请求账本](../kv_manager/request-kv.md) · [StepPlan 与在途追踪](../scheduler/step-plan.md)

1. **首次入场（`new_requests`）**：该 rank 尚未见过该 `request_id`，下发完整初态（`prompt_token_ids`、生成与采样参数、本 rank 所属池的完整初始本地页号列表、`[begin, end)` / `sample` 以及尚未被前缀覆盖的可选 `multimodal_items`，采样与多模态边界见 [采样参数与 GPU 采样执行](../worker/sampling.md)、[多模态推理架构](../worker/multimodal.md)）。
2. **续步增量（`cached_requests`）**：仅对比上次游标提取新增部分：
   - **Full**：仅追加新分配的本地页号 delta（`SlotDeltaPayload` 保持 `std::variant` 开放扩展，为未来 Decode Sparse Offload 混用 HBM/DRAM 页与原地迁址预留变体槽位，当前暂不实现）；
   - **SWA**：追加新页号 delta 并同步裁剪后的窗口起点 `slot_base`；
   - **KDA**：仅在可写槽首次分配或只读初态快照状态变化（绑定/消费释放）时下发变更。
3. **退场清理（`finished_request_ids`）**：将 `Scheduler` 本轮释放的请求 ID 统一排序后下发全部参与 rank（排序确保各 TP rank 回收本地槽位编号严格一致），同时清除本地游标。

## Worker 通道与生命周期（`WorkerChannel`）

`csrc/engine/worker_channel/` 将进程管理与字节传输从 `Engine` 核心逻辑中剥离：

- **统一抽象**：向上提供 `send(rank, payload)`、异步回包接收（落入结果队列并触发 `WakeupSignal::notify()`）与 Worker 异常退出回调。
- **分级实现**：
  - **内存通道（单测）**：进程内直连 Mock Worker，毫秒级覆盖握手、多 rank 增量 diff、双步流水线与崩溃容错；
  - **单机通道（首版生产，`IpcWorkerChannel`）**：拉起并监管本机全部 `dp × pp × cp × tp` Python Worker 子进程，注入 `LAOYAO_RANK`、`LAOYAO_WORLD_SIZE`、`LAOYAO_DP_SIZE`、`LAOYAO_DP_RANK`、`LAOYAO_TP_SIZE`、`LAOYAO_PP_SIZE`、`LAOYAO_CP_SIZE`、`LAOYAO_EP_SIZE`、`LAOYAO_KDA_TP_SIZE` 与各域对应的 `LAOYAO_OUTPUT_RANK = topology.output_rank(dp_rank)`；单监控线程通过 `poll` 并发接收全 rank 的 `WorkerOutput`（严格校验：仅 `is_output_rank(r)` 可发带 `step_id` 的步回包，非输出 rank 仅允许发 `step_id = nullopt` 的纯搬运回执），同时实时捕获任意 rank 的异常退出并触发 `WakeupSignal::notify()`；热路径采用 AF_UNIX socketpair 二进制帧（可演进至 POSIX SHM RingBuffer），零 gRPC 拷贝开销；
  - **多机扩展**：主节点本地 rank 走 SHM/UDS，从节点由节点守护进程（`laoyaoDaemon`）拉起 Worker 并经 **TCP / ZMQ** 连回主节点 `Engine`，上层 `Engine` 代码零改动。
