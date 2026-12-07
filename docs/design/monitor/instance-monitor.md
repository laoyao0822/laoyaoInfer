# InstanceMonitor 实例运行态观测

> **这篇文档讲什么**：单个共享域推理实例如何无侵入地采集 `Scheduler`、`KVManager`、`Engine` 三层运行态数据，并通过**同进程旁路 HTTP 线程**对外暴露 `/health`、`/load`、`/metrics`，同时供内部 `LoadBalancer` 零拷贝直读。  
> **核心设计**：**采集分层（核心模块零依赖 `Monitor`，只暴露极薄纯只读 `Stats`）、收口统一（`InstanceRuntime` 持唯一 1 个 `InstanceMonitor`）、热冷分离（`LoadSnapshot` 常开服务内外路由，`MetricsSnapshot` 旁路可开关）、单进程旁路 HTTP 暴露（C++ 无 GIL，零跨进程通信与零第三方 HTTP 依赖）**。

## 进程、线程与模块边界

数据面（推理 token 流）走 gRPC，监控与负载面（Gateway 集群路由、K8s 探活、Prometheus 刮取）走独立 HTTP 端口，均收敛在单个 C++ 主进程内：

```text
  [外部进程] laoyaoGateway / K8s / Prometheus
     ├── 数据面 (gRPC RequestService) ─────────────► 线程 2：RequestServer (gRPC 后台线程)
     └── 监控/负载面 (HTTP /health /load /metrics) ─► 线程 3：MonitorHttpServer (旁路 HTTP 线程)
                                                            │ 仅拷贝不可变 shared_ptr / 读 atomic<bool>
                                                            ▼
  [laoyao-infer C++ 主进程]                         InstanceMonitor (同进程纯内存)
                                                            ▲ 步末一次性采集写入 working_ 并发布
                                                  线程 1：InstanceRuntime 控制线程
                                                    (Scheduler + KVManager + Engine)
                                                            │ AF_UNIX socketpair
                                                            ▼
  [子进程] Python GPU Worker × N（无独立 HTTP/Monitor；未来 GPU 细粒度指标随 WorkerOutput 捎带）
```

`csrc/monitor/` 内部严格将**内存汇聚状态**与**HTTP 协议暴露**拆开，保持零循环依赖：

```text
csrc/monitor/
├── load_snapshot.h              # 纯值类型：DomainLoad + InstanceLoadSnapshot（热负载，常开）
├── metrics_snapshot.h           # 纯值类型：InstanceMetricsSnapshot（累积计数器 + 可扩展直方图）
├── instance_monitor.{h,cpp}     # 纯内存单写多读观测器（零网络依赖，供内部直读与外部拉取）
└── monitor_http_server.{h,cpp}  # 同进程旁路只读 HTTP/1.1 线程（纯 POSIX socket + poll，仅读 InstanceMonitor）
```

```mermaid
flowchart TD
    SCH["Scheduler (只读 SchedulerStats)"] --> RT["InstanceRuntime 步末采样 (控制线程零锁)"]
    KV["KVManager (capacities / pool_metas / KVStats)"] --> RT
    ENG["Engine (只读 EngineStats)"] --> RT
    RT --> MON["InstanceMonitor (纯内存单写多读)"]
    MON -->|"控制线程零锁读 domains()"| LB["内部 LoadBalancer (只吃 span of DomainLoad)"]
    MON -->|"旁路只读快照与 atomic healthy"| HTTP["MonitorHttpServer (同进程旁路 HTTP 线程)"]
    HTTP -->|"GET /health (200/503)"| K8S["K8s 探活 / Gateway 故障摘除"]
    HTTP -->|"GET /load (JSON)"| GW["外部 laoyaoGateway 集群路由"]
    HTTP -->|"GET /metrics (Prometheus)"| PROM["Prometheus / 监控大盘"]
```

- **核心模块零耦合**：`KVManager`、`Scheduler`、`Engine` 均**不依赖 `csrc/monitor/`**，彼此继续保持完全解耦；单测可零开销脱离监控运行。
- **配置开关（`MonitorArgs`）**：`monitor.listen`（如 `0.0.0.0:9090`，默认留空不启 HTTP 线程）与 `monitor.enable_metrics`（默认 `true`，关闭时 `/health` 与 `/load` 及内部 `LoadSnapshot` 仍照常工作）。[启动配置](../config/server-args.md)

## 热负载与可观测指标分离

| 通道 | 结构体 | 内容 | 消费方与开关 |
| --- | --- | --- | --- |
| **热负载（Gauge）** | `InstanceLoadSnapshot` + `DomainLoad[]` | `version`、`timestamp_us`、`healthy`、`waiting_requests`、`active_requests`、`in_flight_steps`、`dram_free_pages` / `dram_total_pages`；各 DP 域 `DomainLoad{domain_id, active_requests, active_tokens, hbm_free_pages, hbm_total_pages, ema_step_latency_us}` | 内部 `LoadBalancer`（控制线程零锁直读）+ 外部 `laoyaoGateway`（`GET /load`）；**永远常开** |
| **可观测（Counter）** | `InstanceMetricsSnapshot` | 累积请求完成/取消/失败数、prompt/generated token、前缀命中 token、水位 Demote/Drop 页数、执行步数、EP `Dummy` 步数、MTP 接受 token、最近步耗时（预留 TTFT/TPOT 直方图扩展位） | Prometheus 刮取（`GET /metrics`）与旁路日志；**可按 `enable_metrics` 开关** |

- **客观状态与单请求信号分离**：`DomainLoad` 仅表达客观域负载；单条请求独有的前缀命中槽数（`prefix_hit_slots`）留在路由层 `RouteContext` 中与 `std::span<const DomainLoad>` 组合，不混入 `Monitor`。

## 三层只读采集契约

| 来源模块 | 只读接口 | 采集字段 |
| --- | --- | --- |
| **`Scheduler`** | `stats()` → `SchedulerStats` | `waiting_requests`、`active_requests`、各域 `active_requests / active_tokens`、累计 `requests_admitted / finished / cancelled / failed`、`prompt_tokens_total`、`generated_tokens_total` |
| **`KVManager`** | `capacities()` / `pool_metas()` + `stats()` → `KVStats` | 各 DP 域 HBM 瓶颈池 `free / total`、整机共享 DRAM `free / total`、累计 `prefix_hit_tokens_total`、`watermark_demote_pages_total`、`watermark_drop_pages_total` |
| **`Engine`** | `stats()` → `EngineStats` | `healthy`、`in_flight_steps`、累计 `executed_steps_total`、`dummy_steps_total`、`mtp_accepted_tokens_total`、`last_step_latency_us` 与各 DP 域平滑步耗时 `domain_ema_step_latency_us`（`StepResultCollector` 测 `submit → assemble` 真实耗时，零额外 IPC） |

## 旁路 HTTP 端点与容错契约（`MonitorHttpServer`）

仅接受只读 `GET`（短连接 `Connection: close`，请求头上限 4KB、读写超时 200ms），任何 socket 异常在旁路线程内静默消化，**绝不阻塞或影响推理主控线程**：

| 端点 | 状态码 | 格式 | 行为 |
| --- | --- | --- | --- |
| **`GET /health`** | 健康 `200` / 不健康 `503` | `application/json` | 直读独立 `std::atomic<bool> healthy_`，即使控制线程卡住或正在优雅停机也能立即返回 `{"healthy":true/false}` |
| **`GET /load`** | `200` | `application/json` | 调 `monitor.load_snapshot()` 返回精简 JSON（含实例级负载与 `domains` 数组），供 `laoyaoGateway` 集群路由与流控 |
| **`GET /metrics`** | 开启 `200` / 关闭 `404` | `text/plain; version=0.0.4` | 调 `monitor.load_snapshot()` + `monitor.metrics_snapshot()` 输出标准 Prometheus 文本指标 |
| 其他路径 / 非 `GET` | `404` / `405` | `text/plain` | 快速拒绝 |

## 线程模型与启停顺序

1. **单写多读无撕裂**：仅 `InstanceRuntime` 控制线程在 `drive_once()` 步末将三方统计一次性写入 `working_` 并调用 `publish()`（极短锁替换不可变 `std::shared_ptr<const ...>`），控制线程热路径零锁读 `domains()`，旁路 HTTP 线程拿快照后立即放锁做 JSON/Prometheus 格式化；
2. **故障与停机联动**：Worker 崩溃触发 wakeup 回调时立刻将 `monitor.set_healthy(false)`；实例优雅停机时**先置 `healthy = false`**（让 `/health` 立刻返回 `503` 摘除新流量），再停 `RequestServer`（gRPC）与 `Engine`，最后经 `stop_pipe_` 优雅关闭 `MonitorHttpServer`。[实例运行时](../runtime/instance-runtime.md) · [Engine 总览](../engine/engine.md) · [启动配置](../config/server-args.md)
