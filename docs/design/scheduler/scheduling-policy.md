# SchedulingPolicy 选批策略

> **这篇文档讲什么**：Scheduler 如何在请求名额和 uncached token 预算内排序、截短并挑出本轮批次。  
> **核心设计**：Prefill 与 Decode 复用同一套策略接口，按收件时间 `received_at` 做 FCFS 选批；Prefill 按剩余预算动态截短吃满 `max_batch_tokens`，Decode 尊重候选区间宽度（常规 `1`，MTP 为 `1 + K` 截断至 `max_end`）且**原子扣减不做半截截短**。

## 策略归属与配置

每个推理实例持有独立的 `SchedulingPolicy`，由实例 `role` 决定单步区间规则、`schedule_policy` 选择排序策略（属于 `scheduler` 配置组，命令行优先于 YAML）：

```yaml
scheduler:
  schedule_policy: fcfs
```

## 接口与规则

```cpp
std::vector<BatchItem> select_batch(std::span<const Candidate> candidates, BatchBudget budget) const;
```

| 接口项 | 含义 |
| --- | --- |
| `candidates` | 本轮候选，借用 Scheduler 持有的 `ActiveRequest` 及单步允许计算的 uncached 区间上限 `[begin, limit)`。 |
| `budget` | 本批剩余的请求名额和可计算的 uncached token 数。 |
| 返回值 | 按批内顺序排列的 `BatchItem`：Prefill 动态截短为 `[begin, min(limit, begin + remaining_tokens))`，Decode 原子纳入完整 `[begin, limit)`（剩余预算不足时不半截截短，留待下步）；空列表表示无请求入选。 |

- **排序**：按首次收件单调时间 `received_at` 从早到晚排序（时间相同保留原序），Prefill 续块沿用原收件时间不掉队。
- **预算扣减**：每条占 1 个名额；Prefill 扣减实际截短后的 uncached token 数，Decode 扣减完整候选宽度 `limit - begin`，名额或可用 token 不足即结束本轮。[选批实现](../../../csrc/scheduler/batching/scheduling_policy.cpp)
- **`fcfs`**：按到达顺序依次选取，Prefill 动态截短吃满 `max_batch_tokens`；枚举保留供后续扩展 `lpm` / `priority` 等排序策略。
