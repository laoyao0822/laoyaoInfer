# SchedulingPolicy 选批策略

## 策略归属与配置

每个推理实例的 C++ Scheduler 持有自己的 `SchedulingPolicy`。Prefill 和 Decode 实例复用同一套实现。实例 `role` 决定每条候选取一个 Prefill chunk 或一个 Decode token 位置，`schedule_policy` 选择选批算法。

`schedule_policy` 属于 `scheduler` 配置组。`ServerArgs` 在启动时解析并校验该值。命令行和 YAML 同时指定时，以命令行的值为准。
命令行参数 `--schedule_policy fcfs` 对应以下 YAML 配置。

```yaml
scheduler:
  schedule_policy: fcfs
```

## 与 Scheduler 的接口

Scheduler 选取下一批时调用本实例的 `SchedulingPolicy::select_batch`。请求由 Scheduler 持有，输入和结果都借用本轮的请求。

```cpp
std::vector<BatchItem> select_batch(std::span<const Candidate> candidates, BatchBudget budget) const;
```

| 接口项 | 含义 |
| --- | --- |
| `candidates` | 本轮候选。每项包含对 `ActiveRequest` 的只读引用和单步允许计算的区间上限 `[begin, limit)`（仅计未命中缓存的 token）。 |
| `budget` | 本批剩余的请求名额和可计算的 uncached token 数。 |
| 返回值 | 按批内顺序排列的 `BatchItem`。Prefill 按剩余预算动态截短到 `[begin, min(limit, begin + remaining_tokens))`，Decode 取 `[begin, begin + 1)`。空列表表示本轮没有请求入选。 |

按本实例的收件时间 `received_at` 从早到晚选取候选。收发线程首次收到完整提交时用单调时钟记录该值。Prefill 续块沿用请求原有的收件时间，与本轮其他就绪候选一起排序。时间相同的候选保留传入顺序。

每条入选请求占一个请求名额。Prefill 按实际截短后的 uncached token 数扣减预算，Decode 扣减一个 token。名额或 token 预算耗尽时结束选批。[选批实现](../../../csrc/scheduler/batching/scheduling_policy.cpp)

- **`fcfs`** 按到达顺序依次选取请求，Prefill 在剩余预算内动态截短吃满 `max_batch_tokens`，预算或名额耗尽时结束本轮。
