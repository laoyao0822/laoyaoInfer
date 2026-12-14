# Scheduler 的单步调度

> **这篇文档讲什么**：单个共享域推理实例内全局唯一 `Scheduler` 如何按 step 收发请求、分离决策计算落点（DP / Dynamic CP）与写入目标存储池、选批拿显存，并按提交顺序确认执行结果。  
> **核心设计**：每个共享域（同机 / 同 EP-NVLink-DRAM 域）全局仅设 1 个 `Scheduler`，不持有 `Engine`，由外层运行时（[实例运行时](../runtime/instance-runtime.md)）驱动 `apply_result()` 结账、`step()` 产出逻辑 `StepPlan`；通过双步流水线在 GPU 执行第 N 步期间提前准备第 N+1 步。

## 一轮调度的执行顺序

外层控制循环收到 `StepResult` 时先调 `Scheduler::apply_result()` 更新请求与 KV 状态，再调 `Scheduler::step(domain_loads)`（由 `InstanceRuntime` 零锁传入 `InstanceMonitor::domains()`）推进单步调度并产出逻辑 `StepPlan` 交给 Engine 异步执行。[Scheduler 实现](../../../csrc/scheduler/scheduler.cpp)

1. **取件**：调用一次 `request_io.take_for_step(step_id)` 取得本轮入站快照，按序登记新提交（初始 `WAITING`）与取消意图；同批提交后立刻取消且无在途步时直接确认取消并清理。
2. **退场释放、远端拉取与水位驱动**：
   - 将已停止或 P 侧交接完成且在途归零的请求经 `KVManager::exchange(..., released)` 释放资源、移出活跃表并同步解绑 `DomainPlacement`；
   - 带远端 KV 引用的 `WAITING` 请求提交异步拉取（`KVTransferCoordinator::submit_pull()`），拉取完成前留在 `WAITING`；纯 Decode 实例的本地 `WAITING` 请求经 `KVManager::exchange()` 核验是否已全量命中前缀；当未满在途上限且当前无在途搬运时开启 `plan_watermark`，执行 DRAM Drop 并返回本步新颁发的 Demote `MigrationLease` 列表；
   - **Prefill / Hybrid 的本地 `WAITING` 请求不在此阶段提前 `exchange()` pin 缓存或转入 `READY`**，继续留在 `WAITING` 等待下一步统一选批与原子准入（保证 `waiting_requests` 真实反映排队深度，且排队请求不锁死可淘汰前缀缓存）。
3. **分域选批、`WAITING` 原子准入与批量备齐 KV**：未满在途上限时，对 `WAITING` 请求按 FCFS 仅截取队首最多 `max_batch_size * dp_size` 条经只读 `KVManager::prefix_hits_by_pools(..., for_prefill=true)` 探测各域前缀命中（不加 pin、不污染 LRU，避免高积压时全量重算哈希），单 DP 归域 `0`、多 DP（要求 `domain_loads.size() == dp_size`，否则 fail-fast）经 `DpLoadBalancer::select_domains()` 批量防惊群选域并结合探测命中计算 uncached chunk 区间；按 `DomainPlacement` 将可执行候选（含在跑与 `WAITING`）分桶到各 DP 域，对每个 `dp ∈ [0, dp_size)` **独立按单域 `{max_batch_size, max_batch_tokens}` 预算**调用 `SchedulingPolicy::select_batch()`，随后将本域候选区间整批交给 `KVManager::prepare(items, placement.hbm_pools(dp), &promotions)`：
   - **必选准入（FCFS 截断）**：对 `WAITING` 请求原子完成前缀匹配 pin 与首步物理槽预留（若显存不足立即回滚释放 pin 与临时账本，**继续留在 `WAITING` 并解绑未生效域放置**）；对已在跑请求合并 L2 `Promote` 升迁与新增缺口一次原子预留；首条显存不足即截断该域本轮放行（不阻塞其他 DP 域）；
   - **组件可选扩展（Best-Effort）**：仅对已放行项用剩余余量由底层组件执行可选快照/轮转（`Scheduler` 零感知）；
   - 放行的新请求在此刻调用 `admit()` + `begin_prefill()` / `begin_decode()`，所有域结果合并为 1 份全局 `StepPlan`（每条 `ScheduledItem` 携带 `compute_domains = {dp}`），按「Promote 在前、Demote 在后」顺序挂入 `StepPlan::migrations`，登记在途后返回。
   - **当前并发模式约束（Fail-Fast）**：实例运行时当前仅支持**单 DP（`dp_size == 1`）**与 **EP / 跨 DP KDA-TP 锁步多 DP（`dp_size > 1 && lockstep_group_size() > 1`）**，`dp_size > 1 && lockstep_group_size() <= 1` 在 `ServerArgs::parse` 与 `InstanceRuntime` 构造期直接报错；锁步下 `InFlightSteps` 保持全局严格 FIFO，全实例空闲返回 `nullopt` 挂起，仅部分域有活时由 `Engine` 的 `StepPlanPipeline` 自动为空闲 DP 域下发 `Dummy`。[DP 负载均衡](dp-load-balancer.md)

GPU 执行第 N 步 forward 期间，控制线程可为第 N+1 步取件和组批；依赖可由设备按序满足时提前提交，需要 CPU 确认依赖的请求留到后续轮次，其他就绪请求继续组批。

## 每个 step 取一次入站消息

`step_id` 是本实例递增的 CPU 调度轮编号（空轮也占号）。快照以取件时的队尾为界，此后入队的消息留到下一轮；重复或过期编号返回空批次。同一提交只消费一次，启用空闲等待时入站消息可唤醒控制循环。[RequestIO 设计](request/request-io.md)

## 哪些请求能入批

候选请求须有本步可执行的 token 区间且 `stopping()` 为 `false`：本地新请求在 `WAITING` 态按 FCFS 参与准入竞争，放行时直接完成 `admit()` 并进入 `PROMPT` / `DECODE`（预算或显存不足则零副作用留在 `WAITING` 排队）；跨实例交接就绪的 `READY` 与在跑的 `PROMPT` / `DECODE` 每步重新参与选择。收到取消后从本轮起不再编入新计划，但继续确认此前已提交工作的有效结果。[请求归属与生命周期](request/request.md)

## 怎样组 batch

Scheduler 将本轮可执行请求、单步区间上限和剩余预算交给 `SchedulingPolicy::select_batch()`：[选批策略](scheduling-policy.md)

- **Prefill**：已完成 chunk 的 KV 可供续块使用；续块沿用原收件时间，按剩余 uncached token 预算动态截短。
- **Decode**：常规解码每条入选请求安排 `1 + num_speculative_tokens` 上界区间（精确封顶在 `confirmed_kv_tokens + (max_new_tokens - generated_tokens.size())`，避免首 token 已产出时双步流水线多余预提交）。为消除页内高频重复交互，Scheduler 按请求缓存 `RequestKV` 统一汇总的两个标量水位 `{prepared_until, confirm_at}`：
  - **页内跳过与提前 1 步预备下一页**：本步 `end` 与下一步上界 `next_end = min(max_end, end + decode_step_tokens)` 均未超过 `prepared_until` 时直接跳过 `KVManager::prepare()`；若本步仍在页内但感知到 `next_end > prepared_until`（下步将溢页），本步正常放行并 best-effort 提前 1 步调 `KVManager::prepare(end = next_end)` 预备下一页随本步 `ExecutionPlan` 下发（池满静默跳过、不误拒本步）；仅首步 Decode 或 `end > prepared_until` 走必选准入。
  - **按页确认**：`apply_result()` 对非终态 Decode 回包仅在 `confirmed_end >= confirm_at`（跨满整页 / SWA 裁剪 / 释放 KDA `restore_from` / KDA 快照边界）或 `is_terminal` 时调一次 `KVManager::confirm()` 并刷新水位，省去页内步的 O(seq_len) token 拷贝与空转。
- **Hybrid（单机 P+D 混布）**：采用 Prefill-First 分步交替策略——任一 DP 域存在待算 Prefill 候选时优先尝试 `StepKind::Prefill`，若因显存不足导致全部待算 Prefill 均未放行（`admitted == 0`，留在 `WAITING` 排队）且存在在跑 Decode，本步自动转排 `StepKind::Decode` 推进收尾以释放显存，避免在跑 Decode 被排队 Prefill 饿死；正常无待算 Prefill 时将全部在跑 Decode 合批下发 `StepKind::Decode`（直接命中 `CudaGraphPlanner` Full Decode CUDA Graph）。请求完成 Prefill 末块且未触发停止条件时，在下一轮 `retire_and_admit()` 原地经 `ActiveRequest::begin_decode()` 转入 Decode，不触发跨实例交接。

两种 step 都由 Scheduler 通过批量 `KVManager::prepare(..., target_pools)` 向本步目标存储池统一备齐 KV 槽位（已有命中页和已分配页自动沿用，仅补缺口；计算落点与页存储归属解耦，Decode Sparse Offload 当前暂不实现，仅预留冷热分层接口位）；某条请求显存不足时按 FCFS 结束该域本轮放行，未放行的新请求留在 `WAITING` 排队。Engine 读取 `StepPlan` 的计算落点与 `KVManager::find_request()` 的只读页表，按 rank 生成增量打包进 `ExecutionPlan`。

## 提交与结果确认

`StepPlan` 提交后计划固定，Scheduler 登记各请求已提交的计算范围，后续就绪请求竞争下一份计划。[逻辑计划与在途追踪](step-plan.md)

`StepResult` 返回后，经 `Scheduler::apply_result()` 按提交顺序确认结果：先由 `InFlightSteps::complete()` 弹出本步持有的 `MigrationLease` 并与 `completed_transfers` 配对立即经 `KVManager::exchange()` 结算迁址（Demote 原地切址释放旧 HBM 或回滚；Promote 机会式切回热 HBM 或在并发读时保留 DRAM 副本），再确认计算请求的 KV 终点并调用 `KVManager::confirm()` 自动发布新写满整页、裁剪过期槽位及交付增量 `RequestOutput`。达到停止条件的请求待全部在途工作归零后经 `KVManager::exchange(..., released)` 释放资源；P 交接成功后结束本地请求，D 继续生成。[请求进度与 KV 范围](request/request.md#进度归属)

## 双步重叠示例

| Engine / GPU | 同一时段的控制线程 |
| --- | --- |
| 正在为 A 执行第 N 步 Decode。 | 取件收到 B 的提交。B 已就绪，A 下一步依赖可在设备端按序满足，将 A 和 B 编入第 N+1 步提前提交。 |
| 完成第 N 步，无缝开始第 N+1 步。 | 收到第 N 步回包，若 A 命中 EOS，记为最后一个有效输出并标记收尾。 |
| 完成第 N+1 步。 | 确认 B 的结果；过滤丢弃 A 的多余输出，在途归零后释放 A 的资源。 |

若 B 在第一行取件快照之后才入队，则最早竞争第 N+2 步。
