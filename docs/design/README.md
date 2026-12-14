# laoyaoInfer 设计文档导航

> **这篇文档讲什么**：全仓设计文档的模块分层与阅读入口。  
> **核心设计**：按 `config → runtime → scheduler / kv_manager / engine / kv_transfer` 分层解耦，每个模块只暴露请求级或逻辑级边界，互不侵入内部实现。

```mermaid
flowchart TD
    CFG["config · ServerArgs 启动配置"] --> RT["runtime · InstanceRuntime 实例运行时与事件循环"]
    RT --> IO["scheduler/request · RequestIO / ActiveRequest"]
    RT --> SCH["scheduler · 单步调度 / StepPlan / InFlightSteps"]
    SCH --> KV["kv_manager · RequestKV / PrefixManager / KVAllocator"]
    RT --> ENG["engine · Engine / ExecutionPlan / WorkerChannel"]
    ENG -.只读块表.-> KV
    ENG <--> WK["worker · Python GPU Worker / kv_pool / attention / models"]
    RT --> MON["monitor · InstanceMonitor (热负载快照 / 旁路指标)"]
    RT --> XFER["kv_transfer · 跨实例统一 Pull 搬运"]
```

## 文档清单

| 模块 | 文档 | 一句话说明 |
| --- | --- | --- |
| **config** | [server-args.md](config/server-args.md) | 启动参数分组定义、CLI/YAML/ENV 解析与兼容性校验 |
| **runtime** | [instance-runtime.md](runtime/instance-runtime.md) | 实例模块装配、多源粘性唤醒循环与优雅停机顺序 |
| **monitor** | [instance-monitor.md](monitor/instance-monitor.md) | 实例运行态观测：采集分层、热负载 `LoadSnapshot` 与可观测 `MetricsSnapshot` 分离发布 |
| **scheduler** | [scheduler-step.md](scheduler/scheduler-step.md) | 单步调度主流程、组批取页与双步重叠时序 |
| | [dp-load-balancer.md](scheduler/dp-load-balancer.md) | 多 DP 域负载均衡策略（前缀亲和 / 最小负载 / 轮询）与同批虚拟负载防惊群 |
| | [scheduling-policy.md](scheduler/scheduling-policy.md) | 选批接口与动态截短 FCFS 策略 |
| | [step-plan.md](scheduler/step-plan.md) | 逻辑 `StepPlan`/`StepResult` 与 `InFlightSteps` 在途追踪 |
| | [request.md](scheduler/request/request.md) | `ActiveRequest` 生命周期状态机与进度归属 |
| | [request-io.md](scheduler/request/request-io.md) | gRPC `RequestServer` 与 `RequestIO` 双向收发队列 |
| **engine** | [engine.md](engine/engine.md) | 多卡执行协调、两阶段 `KVLayout` 握手、拓扑分区与 MTP 回包规整 |
| | [execution-plan.md](engine/execution-plan.md) | 握手/增量 `ExecutionPlan` 协议与 `WorkerChannel` 边界 |
| | [step-plan-pipeline.md](engine/step-plan-pipeline.md) | `StepPlanPipeline` 编排框架与 `PlannerPhase` 三阶段约束（`Topology`/`Resource`/`ExecutionMeta`） |
| | [kv-delta-planner.md](engine/kv-delta-planner.md) | `KvDeltaPlanner` 游标差量与 Full/SWA/KDA 三类缓存组增量规则 |
| | [kv-transfer-planner.md](engine/kv-transfer-planner.md) | `KvTransferPlanner` 本地池间搬运规划、`tp_shared` 单写者去重与回执协同 |
| | [cuda-graph-planner.md](engine/cuda-graph-planner.md) | `CudaGraphPlanner` 执行形态决策、纯 Decode Full Graph bucket 匹配与多卡锁步对齐 |
| **worker** | [gpu-worker.md](worker/gpu-worker.md) | Python GPU Worker 总览、模块分层、无环边界与两阶段显存握手 |
| | [kv-pool.md](worker/kv-pool.md) | GPU/共享 DRAM 物理池、C++ `memfd` + `SCM_RIGHTS` 分发与统一 `Layer-First` 字节池布局 |
| | [attention-cache.md](worker/attention-cache.md) | 按模型架构拆 `attention/`、零拷贝池视图、块表/状态表与共享前缀 |
| | [plan-execution.md](worker/plan-execution.md) | `RequestSlots`、5 扁平张量、`ForwardContext` 与 `ExecutionPlan` 显式同步 |
| | [sampling.md](worker/sampling.md) | `SamplingParams` 透传校验、槽位驻留、无状态 `(seed, pos)` 随机数与 `laoyaoOps` 四档采样 |
| | [cuda-graph.md](worker/cuda-graph.md) | 控制面定 bucket、两域静态缓冲分离、`AttentionBackend` 3 钩子与降序捕获 |
| | [mtp.md](worker/mtp.md) | 通用 MTP / 投机解码全链路设计：上界预留、有界双步重叠、`Q = 1 + K` 验证与 `Speculator` 插件边界 |
| | [dspark.md](worker/dspark.md) | Kimi K3.1 Pro DSpark 专有设计：5 层 Aux 隐态、KDA 副流 RecoverSSM 提交与 SWA+Markov Draft 流水线 |
| | [kimi-k3.md](worker/kimi-k3.md) | Kimi K3.1 Pro 与 `laoyaoOps`（SM103 AOT）接入设计：KDA/MLA+DSA 池布局、Latent MXFP4 MoE 与 Block AttnRes |
| | [kda-over-ep.md](worker/kda-over-ep.md) | KDA 独立 TP 并行（`parallel.kda_tp_size`）：权重切分、统一 `shard_size` 全局状态池、全路径元数据全局化与 DRAM/NIXL 联动 |
| | [pcp.md](worker/pcp.md) | Prefill 上下文并行（`cp_size > 1`）：`KVManager` 拓扑无关条带池、`CpPlanner`、MLA+DSA 页级 AllGatherKV、Weight-AG 与异构 `PCP8 → DP8` PD |
| | [hisparse.md](worker/hisparse.md) | HiSparse 分层稀疏注意力 KV 卸载：`MLA_KV / INDEXER_K` 双组拆分、NUMA-local `HostDRAM` 主池、3 页环形 Active Tail + Token 级 LRU Hot Cache 与 Full CG 闭环 |
| | [multimodal.md](worker/multimodal.md) | 多模态推理架构（Kimi K3.1 Pro `MoonViT3d + PatchMergerV2`）：模型无关 `MultimodalItem`、`mm-hash` 前缀哈希、前缀命中免编码、GPU Embed Cache 与 `PCP8` 协同 |
| **kv_manager** | [kv-cache.md](kv_manager/kv-cache.md) | 本地 KV Cache 总体分层、对外 6 个接口与主链路 |
| | [request-kv.md](kv_manager/request-kv.md) | 每条请求的 `RequestKV` 账本与 Full/SWA/KDA 组件规则 |
| | [linear-state-snapshot.md](kv_manager/linear-state-snapshot.md) | LinearState（KDA）前缀快照顺路导出、Decode 双槽 COW 轮转与满载 best-effort 策略 |
| | [prefix-manager.md](kv_manager/prefix-manager.md) | 链式 SHA-256 前缀索引、跨组件匹配与按组淘汰 |
| | [kv-allocator.md](kv_manager/kv-allocator.md) | 多物理池原子预留、页号分配与引用计数归还 |
| | [prefix-pin.md](kv_manager/prefix-pin.md) | `PrefixPin` 就绪前缀租约与托管释放规则 |
| | [pending-kv.md](kv_manager/pending-kv.md) | `PendingKV` 异步/共享生产租约与级联失败撤销 |
| | [migration-lease.md](kv_manager/migration-lease.md) | `MigrationLease` 本地 L1↔L2 原地迁址租约与 RAII 回滚规则 |
| **kv_transfer** | [kv-transfer.md](kv_transfer/kv-transfer.md) | 跨实例统一对称 Pull（P→D / P→P / D→P）、`PromptLast`/`PendingKV` 联动与极简 `KVTransferService` |
