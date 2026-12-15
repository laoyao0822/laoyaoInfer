# DpLoadBalancer 多 DP 域负载均衡

> **这篇文档讲什么**：单个共享域多 DP 推理实例内，新请求准入时如何综合各 DP 域实时负载与前缀缓存亲和，选出最优落点域，并在同步批量准入时防止惊群。  
> **核心设计**：**零耦合纯算法模块**（位于 `csrc/scheduler/routing/`，仅消费 `std::span<const DomainLoad>` 与单请求 `RouteRequest`，不依赖 `InstanceMonitor`、`KVManager` 或 `Scheduler` 本体）；**HBM 高水位保护 + 组内归一化综合代价 + 角色区分（Prefill 兼顾前缀计算收益，Decode 侧重显存与 EP 锁步步耗时均衡）+ 同批虚拟负载投影防惊群**。

## 模块边界与配置

`DpLoadBalancer` 与 [SchedulingPolicy](scheduling-policy.md) 对称，专注**新请求入域选址**；同目录下的 **`DomainPlacement`** 负责维护请求入域后的粘性归属与各 DP 域的 `DeviceHBM` 池清单：

```text
csrc/scheduler/routing/
├── dp_load_balancer.{h,cpp}   # 纯路由算法：RoundRobin / LeastLoaded / PrefixAffinity + 批量虚拟负载投影
├── domain_placement.{h,cpp}   # 请求 ↔ DP 域粘性账本 + 启动期预计算各域 DeviceHBM 与入场 allowed_pools（HBM ∪ 配对 DRAM）
└── dp_router.{h,cpp}          # 组合入口：编排 Waiting 批量 L1 HBM 前缀探测、选域绑定与目标/允许池查询（供 Scheduler 单行调用）
```

```mermaid
flowchart LR
    MON["InstanceMonitor::domains()<br/>span of DomainLoad（控制线程零锁）"] --> LB["DpLoadBalancer<br/>select_domain / select_domains"]
    CTX["RouteRequest<br/>prompt_tokens / estimated_new_pages /<br/>prefix_hit_tokens_by_domain"] --> LB
    LB -->|"目标 domain_id（单步同批防惊群）"| SCH["Scheduler 准入与域绑定"]
```

策略通过 `scheduler` 配置组指定（CLI `--dp_balance_policy` 优先于 YAML，默认 `prefix_affinity`）：[启动配置](../config/server-args.md)

```yaml
scheduler:
  dp_balance_policy: prefix_affinity  # prefix_affinity | least_loaded | round_robin
```

## 接口与 Fail-Fast 契约

```cpp
struct RouteRequest {
    std::size_t prompt_tokens = 0;
    std::size_t estimated_new_pages = 0;                         // 估算本请求新增占用页数，用于批量虚拟负载扣减
    std::span<const std::size_t> prefix_hit_tokens_by_domain{};  // 下标为 domain 序号，留空表示无前缀命中信息
};

class DpLoadBalancer {
public:
    DpLoadBalancer(InstanceRole role, DpBalancePolicy policy = DpBalancePolicy::PrefixAffinity,
                   DpBalanceConfig config = {});

    [[nodiscard]] std::size_t select_domain(std::span<const DomainLoad> domains,
                                            const RouteRequest& request = {});
    [[nodiscard]] std::vector<std::size_t> select_domains(std::span<const DomainLoad> domains,
                                                          std::span<const RouteRequest> requests,
                                                          std::span<const std::size_t> remaining_slots = {});
};
```

- **Fail-Fast 与单域槽位上限**：`domains.empty()` 或 `remaining_slots` 长度与 `domains` 不一致直接抛出 `std::invalid_argument`（不做静默返回 `0` 的 fallback）；`config` 中水位阈值或权重越界在构造期即校验抛错。传入 `remaining_slots` 时，任意策略（含 `round_robin`）都会跳过已满域（`remaining_slots[i] == 0`），全部域满时提前截断返回，超限请求留在 `Scheduler` 的 `Waiting` 队列等待，防止溢出 Worker `RequestSlots` 或突破 CUDA Graph 最大档位。
- **单 DP 快速路径**：`domains.size() == 1` 时直接 O(1) 返回 `domains[0].domain_id`，零额外计算开销。

## 选域策略与打分规则

### 1. HBM 高水位保护（`least_loaded` 与 `prefix_affinity` 共用）

为防止热点域显存打满触发频繁驱逐或 OOM，先按 `hbm_high_watermark`（默认 `0.90`）划分候选集：

1. 若存在 `hbm_used_ratio() < hbm_high_watermark` 的低水位域，仅在低水位域中评分选优；
2. 若全部域均已触达高水位，则在全部域中选择 `hbm_free_pages` 最大者（相同则按轮询游标打破平手），确保不会因全高水位而卡死。

### 2. 组内归一化客观负载分 `load_score(d)`

在候选域集合内将 4 个实时量分别归一化到 `[0, 1]`（组内最大值为 `0` 时对应项取 `0`），消除量纲差异：

- `norm_tokens = active_tokens / max_active_tokens`
- `norm_reqs = active_requests / max_active_requests`
- `norm_hbm = hbm_used_ratio()`
- `norm_ema = ema_step_latency_us / max_ema_step_latency_us`

按实例角色分配不同权重（权重和均为 `1.0`）：

| 角色 | `active_tokens` | `active_requests` | `hbm_used_ratio` | `ema_step_latency_us` | 设计意图 |
| --- | --- | --- | --- | --- | --- |
| **Prefill** | `0.45` | `0.15` | `0.25` | `0.15` | Prefill 算力与待算 token 长度最敏感，兼顾显存余量 |
| **Hybrid** | `0.35` | `0.20` | `0.30` | `0.15` | 单机 P+D 混布：均衡 Prefill 待算长度与 Decode 显存/并发 |
| **Decode** | `0.30` | `0.20` | `0.30` | `0.20` | Decode 受显存容量、上下文带宽与 MoE EP 锁步最慢域木桶效应约束 |

### 3. 三种策略行为

| 策略 | 行为 | 适用场景 |
| --- | --- | --- |
| **`round_robin`** | 忽略负载与前缀，按内部递增游标轮询返回 `domains[idx].domain_id` | 压测基线与对照实验 |
| **`least_loaded`** | 经 HBM 高水位筛选后，在候选域中取 `load_score(d)` 最小者 | 无前缀复用或追求绝对负载均衡 |
| **`prefix_affinity`（默认）** | 在 `least_loaded` 基础上叠加未命中计算代价 `uncached_ratio(d) = (prompt - hit[d]) / prompt`：`cost(d) = (1 - w) * load_score(d) + w * uncached_ratio(d)`（默认 Prefill/Hybrid `w = 0.50`，Decode `w = 0.15`） | 生产默认：负载接近时自动亲和复用本域前缀，命中域过载或触达 HBM 高水位时自动溢出到空闲域 |

- **平手打破（Tie-breaking）**：候选域得分在浮点容差（`1e-9`）内相同时，按轮询游标起扫并推进游标，避免低并发且无前缀命中时流量永远压在 DP 0 而导致其他域长期空跑 `Dummy`。

## 批量准入防惊群（虚拟负载投影）

单步 `Scheduler::step()` 可能一次准入多条新请求，此时 `InstanceMonitor::domains()` 尚未进入步末刷新周期。若多条请求都复用同一份冻结快照独立选域，会全部涌向原本最轻的同一个 DP 域（惊群效应）。

`select_domains(domains, requests)` 在局部临时副本 `working` 上逐条选域并立刻叠加**虚拟负载**（不修改外部快照）：

1. `working[idx].active_requests += 1`；
2. `working[idx].active_tokens += delta_tokens`（Prefill/Hybrid 叠加本域实际待算 `uncached_tokens`；Decode 叠加 `prompt_tokens + 1` 反映上下文带宽增长）；
3. `working[idx].hbm_free_pages` 饱和扣减 `estimated_new_pages`。

下一条同批请求立即看到前一条带来的负载变化，确保同批突发流量均匀打散至各 DP 域。

## 粘性放置与分域 HBM 池映射（`DomainPlacement`）

`DpLoadBalancer` 只决定**新请求进哪个 DP 域**；选定后由 `DomainPlacement` 托管全生命周期绑定关系：

1. **启动期预计算各域 HBM 池**：扫描 `KVManager::pool_metas()` 提取每个 `dp ∈ [0, dp_size)` 对应的全部 `DeviceHBM` `PoolId` 列表；多 DP（`dp_size > 1`）场景若任一域缺失 HBM 池直接 fail-fast 抛错。
2. **请求粘性账本**：`bind(request_id, domain_id)` 登记落点（拒绝重复绑定与越界 `domain_id`），Chunked Prefill 续块、Decode 多步与 `Waiting` 未就绪重试均通过 `domain_of(request_id)` 沿用原域；请求退场时 `unbind(request_id)` 释放。
3. **O(1) 池清单查询与分域负载统计**：`build_step_plan()` 按域调用 `KVManager::prepare(id, end, placement.hbm_pools(dp))`；`Scheduler::load()` 按 `domain_of()` 精确填充每个 DP 域的 `domain_activity[dp]` 反馈给 `InstanceMonitor`。

[负载均衡接口](../../../csrc/scheduler/routing/dp_load_balancer.h) · [负载均衡实现](../../../csrc/scheduler/routing/dp_load_balancer.cpp) · [域放置接口](../../../csrc/scheduler/routing/domain_placement.h) · [路由入口](../../../csrc/scheduler/routing/dp_router.h) · [单步调度](scheduler-step.md) · [选批策略](scheduling-policy.md) · [运行态观测](../monitor/instance-monitor.md) · [启动配置](../config/server-args.md)
