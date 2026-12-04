# Scheduler 的单步调度

每个实例的 C++ 控制线程通过 `Scheduler::apply_result()` 消费执行回包、通过 `Scheduler::step()` 推进单步调度并产出逻辑 `StepPlan`（无外部执行循环时 `run()` 仅推进收发）。`Scheduler` 不持有 `Engine`，由外层控制循环在两者之间传递计划与结果。[Scheduler 实现](../../../csrc/scheduler/scheduler.cpp)

## 一轮调度的执行顺序

1. **取件。** 调用一次 `request_io.take_for_step(step_id)`，取得本轮入站快照。
2. **推进请求。** 按快照中的顺序处理提交和取消。提交 A 就把 A 登记进活跃表，初始状态为 `WAITING`。若同批随后取消 A，此时已能找到它。处于 `WAITING` 且没有在途工作的 A 可以直接确认取消，生成结束原因为 `Cancelled` 的 `RequestOutput`。
3. **交付结果并清理。** Scheduler 调用 `enqueue_output()` 将取消结果交给收发线程。结果已入队、本地工作和资源已收尾后，请求进入 `FINISHED`，Scheduler 将其移出活跃表。

接入 KVManager 和 Engine 后，外层循环收到 `StepResult` 时先调 `Scheduler::apply_result()` 更新请求与 KV 状态，再调 `Scheduler::step()` 完成取件、收尾释放、前缀准入、选批拿 KV 并产出逻辑 `StepPlan` 交给 Engine 异步执行。GPU 执行第 N 步 forward 期间，主线程可以为第 N+1 步取件和组批。依赖可由设备按序满足时，下一份计划可以提前提交。需要 CPU 确认依赖的请求留到后续轮次，其他就绪请求继续组批。

## 每个 step 取一次入站消息

`step_id` 是本实例递增的 CPU 调度轮编号，空轮也占用一个编号。快照以取件时的队尾为界，此后入队的消息留到下一轮。同一轮重复取件或传入更早的编号会返回空批次。[RequestIO 设计](request/request-io.md)

同一请求的提交消息只消费一次，后续各轮从活跃表中选择它。接入执行后，即使本轮入站为空，Scheduler 也会继续推进已有请求。启用空闲等待时，入站消息可唤醒调度事件循环。

## 哪些请求能入批

候选请求须有本步可执行的 token 区间，且 `stopping()` 为 `false`。`READY` 请求可以首次入批，处于 `PROMPT` 或 `DECODE` 的请求每步重新参与选择。Scheduler 在本轮取到取消消息后，停止将该请求编入本轮及后续计划，并继续确认先前已提交工作的有效结果。[请求归属与生命周期](request/request.md)

## 怎样组 batch

Scheduler 将本轮可执行的请求、各自可计算的 token 区间，以及本批剩余的请求名额和 token 预算交给 `SchedulingPolicy::select_batch()`，使用策略返回的请求和区间生成计划。[选批策略](scheduling-policy.md)

- **Prefill** 已完成 chunk 的 KV 可供续块使用。下一段可执行时，请求沿用原收件时间，与其他就绪请求共同参与本轮选批。
- **Decode** 常规解码在本轮预算内为每条入选请求安排一个 token 位置。

两种 step 都由 Scheduler 通过 `KVManager::prepare()` 备齐本步所需的本地 KV 槽位：已有命中页或先前已分配页自动沿用，仅补足缺口。某条请求本轮显存不足时直接结束本轮选批。Engine 通过 `KVManager::find_request()` 读取块表并按 rank 生成增量打包进 `ExecutionPlan`。

## 提交与结果确认

Engine 接收 `StepPlan` 后，计划固定，Scheduler 登记各请求已提交的计算范围。之后就绪的请求可以竞争下一份尚未提交的计划。[逻辑计划与在途追踪](step-plan.md)

`StepResult` 返回后，经 `Scheduler::apply_result()` 按提交顺序确认实际输入的 KV 终点，并调用 `KVManager::confirm()` 自动发布新写满整页、裁剪过期槽位。有新增 token 或结束原因时，将 `RequestOutput` 交给 `RequestIO`。达到停止条件的请求进入收尾，等相关的在途计算和传输完成后经 `KVManager::exchange(..., released)` 释放资源。P 交接成功后结束本地请求，D 继续生成。[请求进度与 KV 范围](request/request.md#进度归属)

## 两条请求的时序

| Engine / GPU | 同一时段的 Scheduler 主线程 |
| --- | --- |
| 正在为 A 执行第 N 步 Decode。 | 为下一步取件，收到 B 的提交。B 的输入和 KV 已就绪，A 的下一步输入可在设备端按序取得，主线程将 A 和 B 编入第 N+1 步并提交。 |
| 完成第 N 步，开始执行已提交的第 N+1 步。 | 收到第 N 步的结果，若 A 已生成 EOS，就将这一步记为 A 的最后一个有效输出。 |
| 完成第 N+1 步。 | 确认 B 的结果。若 A 已在第 N 步结束，丢弃 A 的额外输出，待在途工作收尾后释放其资源。 |

若 B 在第一行的取件快照之后才入队，它最早可以竞争本例中的第 N+2 步。
