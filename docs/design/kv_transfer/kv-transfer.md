# 跨实例 KV 传输（Unified Pull）

> **这篇文档讲什么**：`laoyaoInfer` 跨实例 KV 传输（P→D 交接、P→P 前缀复用、D→P 多轮回传及未来 L3 读取）的统一对称 Pull 架构、与 `PrefixPin`/`PendingKV`/`PromptLast` 的租约联动，以及极简控制面/数据面边界。  
> **核心设计**：不做 vLLM 式大一统 `KVConnector`；实例内 L1↔L2 仍归 [KvTransferPlanner](../engine/kv-transfer-planner.md)，跨实例控制面统一走**目标端主导的对称 Pull 握手**（源端复用 `PrefixPin`/`PromptLast` 保页、目标端复用 `PendingKV` 去重与回滚），**物理数据面方向与控制面解耦**——按底层传输后端能力支持 **`RDMA READ`（目标端读）或 `RDMA WRITE`（源端写）**，且全程异步执行、**零侵入 `model.forward()` 与 Full CUDA Graph**。

## 总体架构与对称角色

每个实例（无论 P 或 D）的 `TransferManager` 与 `Engine` 平级挂在 `InstanceRuntime` 中，同时具备**源端导出（Exporter）**与**目标端拉取（Puller）**对称能力：

```mermaid
flowchart LR
    subgraph SRC["源实例 Exporter (P / D / 另一 P)"]
        EX["TransferManager<br/>export_prefix (PrefixPin)<br/>export_request (PromptLast)"]
        SP["PhysicalKVPool<br/>(HBM / 共享 DRAM)"]
    end
    subgraph DST["目标实例 Puller (D / P)"]
        IM["TransferManager<br/>Waiting + PendingKV 去重/托管页<br/>+ 拓扑映射"]
        DP["Worker RdmaTransport<br/>register / read_batch / poll"]
    end
    IM <-->|"KVTransferService (gRPC 3 RPC)"| EX
    SP ==>|"异步 RDMA READ / WRITE (脱离前向)"| DP
```

## 源端导出与 `PromptLast` 托管

| 导出方式 | 适用场景 | 保页机制 | 释放时机 |
| --- | --- | --- | --- |
| **`export_prefix(block_hashes)`** | P→P 前缀复用、D→P 多轮回传 | 按目标端发来的链式 `BlockHash[]` 经 `KVManager::exchange(page_hashes)` 持无状态只读 `PrefixPin`（源端零重算哈希、精确防拉错、支持多读方并发） | 目标端 `ReleaseSource` 或租约 TTL 到期析构 `PrefixPin` |
| **`export_request(req_id)`** | P→D 整请求交接（含未满尾页与 KDA 活槽） | 请求在 P 侧停留 `PromptLast` 冻结 `RequestKV`（0 GPU 计算占用、阻止淘汰与 `relocate()`） | 目标端 `ReleaseSource` 或租约 TTL 到期后 `finish_after_handoff()` 释放 |

- **`PromptLast` 两阶段防死锁**：在 D-Pull 模式下，末块 Prefill 确认且在途归零时，P 先冻结导出并**立刻**向 Gateway 发送 `HandoffComplete(p_addr, export_id)`（让 Gateway 释放 P 负载并选 D），自身继续留在 `PromptLast` 保页直到收到 `ReleaseSource` 或 TTL 超时后再退出并归还 `RequestKV`（满页仍保留在 `PrefixManager` 供后续复用）。未启用 `TransferManager` 时保持原立即交接行为，零开销。
- **同构 `SourceDescriptor`**：两种导出产出完全同构的只读页描述（`lease_id`、`valid_tokens`、各组 `(local_pool_id, page_id)`、可选尾槽与 `handoff_tokens`），拉取端不感知源实例角色。

## 目标端拉取与 `PendingKV` 联动

不新增 `RequestState`，拉取中的请求停留在 `Waiting`（不阻塞其他请求调度）：

1. **先确认源端真实可用区间再统一走 `exchange()` 登记去重与预留**：目标端先确认源端实际存活并已加 `PrefixPin` 的区间（P→P / D→P 先按 `prefill_match_limit()` 截断并查本地命中——本地满命中直接零 RPC 短路，否则携 `min_tokens` 凭链式 `BlockHash[]` 调 `AcquireSource(prefix)`，源端不超过本地长度直接零 pin 返回；P→D 凭 `export_id`），再一次性经 `KVManager::exchange(allocate_targets=true)` 登记 `PendingKV::Target`（PrefixPull 走无状态回填不创建 `RequestKV`，避免绕过 `prefill_match_limit()` 或 OOM 滞留）——并发同前缀请求仅 `produces == true` 分配目标页并发一次 RDMA copy，其余 `produces == false` 自动搭便车等待（并释放多余源端 `PrefixPin`）。[PendingKV](../kv_manager/pending-kv.md)
2. **统一 `PendingKV` 托管零拷贝目标页**：`produces == true` 的满页段（`publish=true`）与 P→D 独占尾页/KDA 活槽（`publish=false`）在同一次原子预留中领真实物理页并挂在 `PendingKV::dst_pages()` 上由租约 RAII 托管（与 `MigrationLease` 共用回滚桥接，失败/析构自动退页，无二次拷贝）。
3. **结算与容错**：
   - 成功：唤醒控制线程凭原 `PendingKV` 经 `exchange(completions)` 一次结算（满页发布进 `PrefixManager` 使全部等待方即刻 `Ready`，独占尾槽原地挂入 `RequestKV` 并推进进度），并异步发 `ReleaseSource` 释放源端；D 侧以 `handoff_tokens` 调 `begin_decode()` 进 `Decode`，P 侧从断点进 `Prompt`。
   - 失败 / 超时：提交失败 `Completion` 立即级联关闭下游搭便车请求，待在途传输彻底结束后析构 `PendingKV` 自动退页；**P→P / D→P 无缝回退本地 Prefill 重算**，**P→D 直接 fail-fast 返回 `Error`**。

## 极简 `KVTransferService` 与数据面边界

- **控制面 gRPC（复用实例现有端口，3 个 RPC）**：
  - `GetPeerInfo`：首次建连缓存对端拓扑、缓存组规格与各 rank RDMA 池描述（无锁读启动快照）；
  - `AcquireSource(export_id | block_hashes)`：获取 `SourceDescriptor`（`export_id` 在进入 `PromptLast` 时已物化，gRPC 线程直接查表零控制线程跳转；`block_hashes` 经入站队列 + `WakeupSignal` 交由控制线程按哈希查表加 `PrefixPin`，零重算哈希且保持 `KVManager` 单线程无锁）；
  - `ReleaseSource(lease_id)`：投递释放命令唤醒控制线程回收 `PrefixPin` 或推进 `PromptLast`（丢包由源端 TTL 兜底）。
- **控制线程每轮统一驱动（`InstanceRuntime::drive_once()`）**：
  - 每次 `WakeupSignal` 唤醒在单线程按固定顺序统一批处理：`1. 收 Engine 回包 → 2. TransferManager 批量结算已完成 Pull（exchange(completions)）、响应远端 AcquireSource(prefix)/ReleaseSource 并清理 TTL 过期导出 → 3. Scheduler 推进 PromptLast / 排班 GPU 计算并交出本轮新 Pull/Export 逻辑意图给 TransferManager 确认物理页与异步发起 copy`。全程 `KVManager` 零加锁，且 GPU 满载（`in_flight` 满）或空闲时传输与导出均不被计算排班阻塞。
- **控制面 Pull 触发与物理传输方向解耦**：
  - **物理 `RDMA READ`（目标端读，如 NIXL）**：`AcquireSource` 返回源页描述 → 目标端 Worker 发起 `RDMA READ` → 完成后发 `ReleaseSource` 释放源端；
  - **物理 `RDMA WRITE`（源端写，如 Mooncake / 避开网卡读原子槽限制）**：目标端确认源端可用区间并由 `PendingKV` 预留目标页后附带目标地址触发源端写 → 源端 Worker 直接 `RDMA WRITE` 写完后当场释放 `ExportLease`/`PrefixPin` 并回执目标端（省一次 `ReleaseSource` RTT；取消时立即提交失败 `Completion` 通知下游并持有 `PendingKV` 至在途写结束再析构退页，防越界覆盖）。
- **数据面薄接口与 C++/Python 隔离边界**：
  - 复用连续 `Layer-First` [PhysicalKVPool](../worker/kv-pool.md)（每个 HBM / 共享 DRAM 池在 `InitKV` 后仅注册 1 次，由 `InitAck` 回报不透明 `agent_metadata` 与每池 `Layer-First` 几何，C++ 侧零 NIXL/UCX 外部依赖）；
  - 拓扑校验、`Layer-First` 逐层切片展开与连续页合并统一收口在 C++ `TransferPlanner`（按 `(pp, shard_rank)` 与 `shard_size` 统一对齐，支持同构 TP、`tp_shared` 异构 TP、同 `shard_size` 的跨 DP/CP 共享池 1-to-1 直传（如 P(`TP=8/4` 或 `CP=8`) ↔ D(`DP=8, TP=1, kda_tp=8/4`) KDA）、双向异构 `CP>1 ↔ CP=1` PCP 条带页 8→1 / 1→8 并行直拉（含 D 侧 HiSparse `HostDRAM` 主池与 KDA/SWA L2 `HostDRAM` 零回迁直供 `D→P` `PrefixPull`，见 [PCP 设计](../worker/pcp.md) 与 [HiSparse 设计](../worker/hisparse.md)）、源/目标异构 `num_blocks` 与 HBM↔DRAM 跨层，未支持组合 fail-fast）；
  - C++ `IpcTransportBackend` 经每 rank 独立异步 Unix socket（`LAOYAO_TRANSFER_FD`）向 Python Worker 的专用后台线程（`TransferWorkerLoop`）派发按需 `LoadPeerAgent` 与 `SubmitTransferBatch`，Python 侧按需懒加载可插拔传输后端（当前接入 NVIDIA NIXL UCX，未启用时不 import，全程零侵入 `model.forward()` 与 Full CUDA Graph）；
  - **Decode 零同步 PD 强一致护栏**：
    - **按需 GPU Event 替代每步全流同步**：Worker 启用跨实例传输时，Decode 步**不执行 `stream.synchronize()`**，仅在步尾非阻塞记录 8 槽环形 `torch.cuda.Event(blocking=True)`（`ModelRunner.record_kv_ready()`）；`TransferWorkerLoop` 仅在实际发起 RDMA 批次前按需调 `wait_kv_ready()` 等待最新 GPU KV 写入落盘；Prefill 步为保障单边 `P→D` / `P→P` `RDMA READ` 可见性保留步尾同步与 CP/TP 屏障；
    - **完成态严格顺序保证**：Decode `D→P` 经 `AsyncOutputSender` 在该步计算与副流全部落盘后才回传 `WorkerOutput` 触发 `KVManager::confirm()` 发布整页；请求结束/取消/Handoff 退场由 `Scheduler` 门禁 `!in_flight_.has_in_flight(id)` 保证全部在途 GPU 步完成后才释放物理页，`KVManager` 保持零 `step_id` 侵入。
- **单边压测与开发辅助（`--kv-transfer-backend fake`）**：
  - 由轻量级 `FakeTransferCoordinator` 实现同一 [KVTransferCoordinator](../../../csrc/scheduler/kv_transfer_coordinator.h) 接口，**零请求协议污染、零 gRPC、零 NIXL、零 Worker 传输线程/socket，且零侵入 `KVManager`**，仅允许 `role=prefill` 或 `role=decode`（`role=hybrid` fail-fast）：
  - **Fake Prefill（`role=decode`）**：无 `remote_kv` 请求按 `max_batch_size * dp_size` 槽位上限经 `DpRouter` 选域后，与真实 `TransferManager` 复用完全同一套 `KVManager::exchange()` + `PendingKV::Target(publish=false)` 契约（跳过远端 RPC 与 RDMA 拷贝），按各组 `required_pages()` 原子预留并原地结算 `[0, prompt_len)` 存活槽（Full/HiSparse 全量页、SWA 仅尾部窗口页、KDA 1 份工作槽；池满留在排队队列随 `drive()` 按目标池 FCFS 背压重试；`publish=false` 绝不发布假前缀），以空 `handoff_tokens` 走真实 Decode 路径生成完整 `max_new_tokens`；Worker 同步启 `--zero-init-kv` 在 `init_kv()` 一次性清零 HBM 物理池与 HiSparse GPU Slab 防止未初始化 NaN。
  - **Fake Decode（`role=prefill`）**：Prefill 完成后 `export_request()` 立即返回合成 `HandoffMeta` 并入队 `ExportRelease`，下一轮 `retire_and_admit()` 立刻退出 `PromptLast` 释放 `RequestKV`，免去起真实 D 实例或等 TTL。

[设计总览](../README.md) · [PendingKV](../kv_manager/pending-kv.md) · [PrefixPin](../kv_manager/prefix-pin.md) · [Request 生命周期](../scheduler/request/request.md) · [物理 KV 池](../worker/kv-pool.md)
