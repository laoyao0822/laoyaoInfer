# Request 生命周期

## 谁持有请求

Gateway 持有客户端请求，维护连接和流式响应。每个推理实例有且只有一个 C++ Scheduler。它按 `request_id` 持有本地 `ActiveRequest`，推进请求状态，记录取消意图、结束原因、已确认的 KV 长度和生成历史。[活跃请求](../../../../csrc/scheduler/request/active_request/active_request.h) · [活跃请求表](../../../../csrc/scheduler/request/active_request/active_request_table.h) · [请求收发](request-io.md)

## 状态流转

P/D 分离时，同一个 `request_id` 在 P、D 两个实例中各有一个本地 `ActiveRequest`。

| 实例 | 正常交接时的本地路径 |
| --- | --- |
| P | `WAITING → READY → PROMPT → PROMPT_LAST → FINISHED` |
| D | `WAITING → READY → DECODE → DECODE_LAST → FINISHED` |

P 的交接完成通知入队、本地工作和资源收尾后，Scheduler 调用 `finish_after_handoff()` 并从活跃表移除请求。此时 P 的 `finish_reason` 留空。D 在 `begin_decode()` 时恢复 P 已确认的生成历史，之后只返回新增 token。同一实例继续执行 Decode 时，由 `begin_decode()` 将本地请求从 `PROMPT_LAST` 推进到 `DECODE`。

| 状态 | 进入该状态的方法 | 进入时机 |
| --- | --- | --- |
| `WAITING` | 构造 `ActiveRequest` | Scheduler 已收到 Gateway 提交的 token IDs，登记请求后可等待其余模型输入、KV 匹配或容量预留。 |
| `READY` | `admit()` | 准入成功，本步计算所需的输入和资源已就绪。 |
| `PROMPT` | `begin_prefill()` | 首个 Prefill 计划已提交。中间 chunk 完成后继续在此状态参与调度。 |
| `PROMPT_LAST` | `confirm_computation()` | 最后一个 Prefill chunk 的结果已确认。回包带有首个 token 时一并交付。 |
| `DECODE` | `begin_decode()` | Decode 所需的 KV 已就绪，交接时带来的生成历史已恢复。每个 step 重新参与调度。 |
| `DECODE_LAST` | `stop_generation()` | Decode 的 EOS、长度上限、取消或错误已确认，等待输出及资源收尾。 |
| `FINISHED` | `finish()` | 终止输出或交接完成通知已交给收发层，本地在途工作与资源已收尾。两种收尾入口共用此转换，Scheduler 随后可移除请求。 |

Scheduler 在某轮取到取消消息后，从该轮起停止为请求提交新工作，继续处理此前已提交工作的有效结果。结果收齐时，若生成尚未因 EOS、长度上限或错误而结束，Scheduler 确认取消。终止输出可以只携带结束原因。[单步取件时机](../scheduler-step.md#每个-step-取一次入站消息)

## 进度归属

| 进度 | 归属 | 更新时机 |
| --- | --- | --- |
| 已提交的计算范围 | Scheduler 的在途 `StepPlan` | Engine 接收计划后，Scheduler 记录每个请求的计算区间，按提交顺序核对回包，每份有效结果只应用一次。 |
| 已确认的 KV 位置 | `ActiveRequest` | `confirm_prefix()` 只更新就绪前缀长度。`confirm_computation()` 按回包的 `confirmed_end` 更新实际输入的连续有效 KV 范围 `[0, confirmed_end)`，从 prompt 起点计数。 |
| 输出交付 | 收发层与 Gateway | `RequestOutput` 携带本次新增的 token，结束原因随最后一份输出返回一次。Gateway 记录已发给客户端的进度。 |

常规 Prefill 的中间 chunk 只确认 KV。末块采样出的首 token 计 1 个生成 token，它自身的 KV 要等它作为输入计算后才能确认。Decode 一次验证多个位置时，生成历史和对外输出都保留到首个 EOS（含）。当前 Decode 接口要求 `confirmed_end <= prompt_token_ids.size() + max_new_tokens`。[计算结果确认](../../../../csrc/scheduler/request/active_request/active_request.cpp)

物理页由 KVManager 管理。发布 KV 时，索引使用实际计算的输入 token 序列，覆盖范围可以延伸到 EOS 后已算好的有效位置。

例如 prompt 长 3、生成预算为 8。P 采样首 token 时，KV 终点为 3。D 用这个 token 单步计算时，终点为 4。如果 D 一次验证的 KV 已确认到 7，且首个输出就是 EOS，本步对外只新增 1 个 token，KV 可按实际输入发布到 7。

若回包只确认了部分区间，Scheduler 先收尾依赖未确认部分的在途工作，再从已确认位置续算。
