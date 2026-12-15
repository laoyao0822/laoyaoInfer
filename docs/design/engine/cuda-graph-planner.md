# CudaGraphPlanner 执行形态与 Bucket 规划

> **这篇文档讲什么**：`CudaGraphPlanner` 如何在 `StepPlanPipeline` 的 `PlannerPhase::ExecutionMeta` 阶段为每步计算统一决策 `Eager` 或 `Full` CUDA Graph 及其对齐 bucket，写入 `ExecutionPlan::graph_meta`，消除 Worker 侧每步跨卡协商。  
> **核心设计**：可选挂载、关闭零开销；仅覆盖纯 Decode **Full CUDA Graph**（不引入 Piecewise / Breakable 分段，**严禁 `torch.compile`**）；只读前两阶段产出的请求与 `kind`，只写 `RankPlanDraft::graph_meta`，绝不增删或退回请求。

## 流水线定位与协议字段

```mermaid
flowchart LR
    P2["Phase 1/2 产出的 StepPlanDraft<br/>ranks[].kind / requests / emit"] --> CG["CudaGraphPlanner<br/>(PlannerPhase::ExecutionMeta)"]
    CFG["CudaGraphPlannerConfig<br/>decode_capture_sizes (严格递增正整数)"] --> CG
    CG -->|"EP 锁步全实例统一 / 非 EP 按 DP 域"| META["RankPlanDraft::graph_meta<br/>→ ExecutionPlan::graph_meta"]
    META -->|"wire_codec (C++ ↔ Python)"| W["Python Worker<br/>(CudaGraphRunner)"]
```

- **协议类型（[execution_plan.h](../../../csrc/engine/plan/execution_plan.h)）**：
  - `GraphMode`：`Eager = 0`、`Full = 1`；
  - `GraphStepMeta`：`{mode, padded_tokens, padded_bs}`；
  - `ExecutionPlan::graph_meta`：`std::optional<GraphStepMeta>`（未挂载 `CudaGraphPlanner` 时保持 `std::nullopt`，`wire_codec` 仅占 1 字节 `0x00` 标志位；存在时紧跟 `u8(mode) + u64(padded_tokens) + u64(padded_bs)`）。
- **配置与装配（[EngineArgs](../config/server-args.md)，Fail-Fast）**：
  - `EngineArgs` 提供 `enable_cuda_graph`（默认 `false`）、`cuda_graph_max_bs`（默认 `0` 表示复用 `scheduler.max_batch_size`）与 `cuda_graph_capture_sizes`（显式指定采集列表，与 `cuda_graph_max_bs > 0` 互斥；开启时最大档位不得超过 `scheduler.max_batch_size`）；
  - `CudaGraphPlannerConfig` 额外接收 `decode_tokens_per_req`（默认 `1`，启用 MTP 时为 `1 + num_speculative_tokens`）；
  - `resolve_decode_capture_sizes(engine_args, max_batch_size)` 在显式列表非空时直接返回，否则按 `default_decode_capture_sizes(effective_max_bs)` 生成默认档位（`[1, 2, 4, 8, 12]` 起，步长依次 `8 → 16 → 32` 截断并包含 `effective_max_bs`）；
  - 构造 `CudaGraphPlanner(CudaGraphPlannerConfig)` 时校验 `decode_capture_sizes` 非空、全为正整数且严格递增、且 `decode_tokens_per_req > 0`，非法配置立即抛 `std::invalid_argument`；`InstanceRuntime` 在 `enable_cuda_graph == true` 且未自定义 `PlannerFactory` 时自动挂载。

## 统一决策与多卡锁步规则

`CudaGraphPlanner::plan_step(StepPlanDraft& draft)` 按以下确定性规则填充 `graph_meta`：

1. **跳过非计算 rank**：`!rank.emit` 或 `rank.kind == ExecutionKind::Cleanup` 的 rank 不执行模型前向，保持 `graph_meta = std::nullopt`。
2. **锁步分组**：
   - **`ep_size > 1`（EP 锁步）**：全实例所有计算 rank（含空闲 DP 域转换出的 `ExecutionKind::Dummy`）归为同一决策组，确保所有参与 EP 集合通信的卡执行严格一致的 `GraphMode` 与 bucket；
   - **`ep_size == 1`（单 DP / 非 EP）**：按 `dp_rank` 独立分组，同 DP 域内全部 TP/PP/CP rank 拿到严格一致的决策。
3. **单组 Bucket 匹配**：
   - **纯 Decode 条件**：组内所有非 `Dummy` 计算 rank 均为 `ExecutionKind::Decode`，且每条请求均满足 `1 <= (req.end - req.begin) <= decode_tokens_per_req`（MTP 下请求末步因 `max_end` 截短仍命中 Full Graph；全 `Dummy` 同步步亦视为满足，按 `max_reqs = 1` 计）。
   - **命中 Bucket**：取组内各非 `Dummy` rank 请求数的最大值 `max_reqs`（全 `Dummy` 为 `1`），通过 `std::lower_bound(decode_capture_sizes, max_reqs)` 选出最小 `bucket >= max_reqs`，组内全部计算 rank（含空闲 `Dummy` 卡）写入 `GraphStepMeta{GraphMode::Full, bucket * decode_tokens_per_req, bucket}`。
   - **Prefill 走 `Eager`、Decode 严禁回退 `Eager`（Fail-Fast）**：组内出现任意 `Prefill` rank 时统一写入 `GraphStepMeta{GraphMode::Eager, 0, 0}`；若为纯 `Decode` 步却出现 `max_reqs > decode_capture_sizes.back()` 或 `end - begin` 超出 `[1, decode_tokens_per_req]`，直接抛出 `std::logic_error`（由上游 `Scheduler` 按 `domain_cap = decode_capture_sizes.back()` 对超限请求在 `Waiting` 排队限流，确保 Decode 永不降级 Eager）。

[CudaGraphPlanner](../../../csrc/engine/planner/cuda_graph_planner.h) · [StepPlanPipeline](step-plan-pipeline.md) · [执行计划协议](execution-plan.md) · [Worker CUDA Graph 设计](../worker/cuda-graph.md)
