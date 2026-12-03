# SchedulingPolicy 选批策略

## 策略归属与配置

每个推理实例的 C++ Scheduler 持有自己的 `SchedulingPolicy`。Prefill 和 Decode 实例复用同一套实现。实例 `role` 决定每条候选取一个 Prefill chunk 或一个 Decode token 位置，`schedule_policy` 选择选批算法。

`schedule_policy` 属于 `scheduler` 配置组。`ServerArgs` 在启动时解析并校验该值。命令行和 YAML 同时指定时，以命令行的值为准。
命令行参数 `--schedule_policy fcfs-maxbatch` 对应以下 YAML 配置。

```yaml
scheduler:
  schedule_policy: fcfs-maxbatch
```

## 与 Scheduler 的接口

Scheduler 选取下一批时调用本实例的 `SchedulingPolicy::select_batch`。请求由 Scheduler 持有，输入和结果都借用本轮的请求。

```cpp
std::vector<BatchItem> select_batch(std::span<const Candidate> candidates, BatchBudget budget) const;
```

| 接口项 | 含义 |
| --- | --- |
| `candidates` | 本轮候选。每项包含对 `ActiveRequest` 的只读引用和本轮可执行的 token 区间 `[begin, limit)`。 |
| `budget` | 本批剩余的请求名额和可计算的 token 数。 |
| 返回值 | 按批内顺序排列的 `BatchItem`。每项给出入选请求及实际计算区间 `[begin, end)`，起点沿用候选的 `begin`，终点由策略在可执行范围和预算内选定。空列表表示本轮没有请求入选。 |

两种策略都按本实例的收件时间 `received_at` 从早到晚选取候选。收发线程首次收到完整提交时用单调时钟记录该值。Prefill 续块沿用请求原有的收件时间，与本轮其他就绪候选一起排序。时间相同的候选保留传入顺序。

每条入选请求占一个请求名额。Prefill 队首的 chunk 可以截短到本批剩余的 token 预算，后续候选按完整 chunk 尝试。Decode 每条入选请求取一个 token 位置。名额或 token 预算耗尽时结束选批。[选批实现](../../../csrc/scheduler/batching/scheduling_policy.cpp)

- **`fcfs`** 依次选取请求，下一条在剩余预算内无法入批时结束本轮。
- **`fcfs-maxbatch`** 先选入队首，再向后扫描。放不下的候选留待下一轮，继续用后面能放下的候选补齐本批。
