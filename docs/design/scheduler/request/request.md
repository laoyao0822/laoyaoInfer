# Request 生命周期

> **这篇文档讲什么**：单条请求在 P/D 实例上的归属关系、状态机流转，以及计算/KV/输出三类进度的归属边界。  
> **核心设计**：每个实例的 Scheduler 独占本地 `ActiveRequest` 并单向推进状态机；已提交范围归 `InFlightSteps`、已确认 KV 位置归 `ActiveRequest`、客户端流式输出归 Gateway，三者解耦互不交叉。

## 谁持有请求

Gateway 持有客户端请求并维护连接与流式响应。每个推理实例有且只有一个 C++ Scheduler，按 `request_id` 持有本地 `ActiveRequest`，推进状态并记录取消意图、结束原因、已确认 KV 长度和生成历史。[活跃请求](../../../../csrc/scheduler/request/active_request/active_request.h) · [活跃请求表](../../../../csrc/scheduler/request/active_request/active_request_table.h) · [请求收发](request-io.md)

## 状态流转

P/D 分离时，同一个 `request_id` 在 P、D 实例上各有一份本地 `ActiveRequest`：

| 实例 | 正常路径 |
| --- | --- |
| P | `WAITING → READY → PROMPT → PROMPT_LAST → FINISHED` |
| D | `WAITING → READY → DECODE → DECODE_LAST → FINISHED` |

| 状态 | 入口方法 | 含义 |
| --- | --- | --- |
| `WAITING` | 构造 `ActiveRequest` | 已收到 Gateway 提交的 token IDs，等待前缀匹配、KV 就绪或准入。 |
| `READY` | `admit()` | 准入完成，本步计算所需输入与资源已就绪。 |
| `PROMPT` | `begin_prefill()` | 首个 Prefill 计划已提交，中间 chunk 完成后保持此状态续排。 |
| `PROMPT_LAST` | `confirm_computation()` | 末块 Prefill 已确认（含首 token 输出）；启用跨实例传输时先导出并立即通知 Gateway `HandoffComplete`，继续保页直至远端释放或 TTL 超时后再经 `finish_after_handoff()` 结束（[跨实例 KV 传输](../../kv_transfer/kv-transfer.md)），同实例续解则由 `begin_decode()` 推进到 `DECODE`。 |
| `DECODE` | `begin_decode()` | Decode KV 已就绪、交接历史已恢复，每步重新参与调度。 |
| `DECODE_LAST` | `stop_generation()` | 已确认 EOS、长度上限、取消或错误，等待在途与资源收尾。 |
| `FINISHED` | `finish_after_cleanup()` / `finish_after_handoff()` | 终止输出或交接通知已入队、在途工作与资源已收尾，可移出活跃表。 |

收到取消消息后，从本轮起停止为请求提交新工作，但继续确认此前已提交工作的有效结果；收齐时若未因 EOS / 长度上限 / 错误结束，再确认取消并发出终止输出。[单步取件时机](../scheduler-step.md#每个-step-取一次入站消息)

## 进度归属

| 进度 | 归属 | 更新时机 |
| --- | --- | --- |
| 已提交的计算范围 | `InFlightSteps` | 提交 `StepPlan` 时登记区间，按提交顺序核对回包，每份有效结果只应用一次。 |
| 已确认的 KV 位置 | `ActiveRequest` | `confirm_prefix()` 更新就绪前缀；`confirm_computation()` 按 `confirmed_end` 更新从 prompt 起点计数的连续有效 KV `[0, confirmed_end)`。 |
| 输出交付 | 收发层与 Gateway | `RequestOutput` 携带新增 token，结束原因随最后一份输出返回一次。 |

- Prefill 中间 chunk 只确认 KV；末块采样首 token 计 1 个生成 token，其自身 KV 等作为输入计算后确认。
- Decode 支持单步验证多个位置（如 MTP）：输出保留到首个 EOS（含），KV 索引按实际输入序列发布且要求 `confirmed_end <= prompt_size + max_new_tokens`。例如 prompt 长 3、预算 8：P 末块终点为 3，D 单步后为 4；若 D 一次验证到 7 且首个输出即 EOS，则对外新增 1 个 token，KV 可按实际输入发布到 7。[计算结果确认](../../../../csrc/scheduler/request/active_request/active_request.cpp)
- 若回包仅确认部分区间，先收尾依赖未确认部分的在途工作，再从已确认位置续算。
