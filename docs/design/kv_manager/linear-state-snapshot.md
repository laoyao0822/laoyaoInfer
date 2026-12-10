# LinearState（KDA）前缀快照与零拷贝 COW 轮转

> **这篇文档讲什么**：线性注意力缓存组（如 KDA）如何在 Prefill 与 Decode 阶段生成、发布与回收前缀快照，并与 MLA / Full Attention 联合参与前缀缓存复用及批准入。  
> **核心设计**：所有组件差异全部收敛在 `csrc/kv_manager/components/linear_state.h`、`KvDeltaPlanner` 的 `LinearState` 分支与 Python `attention/kda_attn.py` 内部；**`Scheduler`、`StepPlan`、`InFlightSteps`、`StepPlanPipeline`、`Engine`、`ModelRunner` 与 `KVManager` 门面均零感知 KDA/MLA 差异**。

## 分层边界与控制面零感知

| 层次 | 职责 | 对 KDA/MLA 差异的感知 |
| --- | --- | --- |
| **`Scheduler` / `StepPlan` / `Engine`** | 按 FCFS 选批并一次性调用 `KVManager::prepare(items, target_pools, &promotions)` 拿到放行条数 `admitted`；回报时透传 `KVManager::confirm(id, inputs, is_terminal)` | **零感知**（既不感知缓存组类型，也不感知快照/轮转/工作槽概念） |
| **`KVManager` 门面** | 批量 `prepare()` 先按 FCFS 完成整批跨组原子必选准入（`WAITING` 失败零副作用回滚），再对已放行项按组回调组件可选扩展；`confirm()` 统一执行发布与回收 | **零类型分支**（全走 `GroupKV` 统一接口） |
| **`components/linear_state.h`** | `LinearStateGroup` / `LinearStateRequestKV` 私有实现必选准入计费（首步 `1` 槽、运行中 `0` 槽）、对齐检查、Prefill 顺路导出规划、Decode 双槽轮转与 `latest_only` 清理 | **全部控制面策略收敛于此** |
| **`KvDeltaPlanner`** | 既有 `CacheGroupKind::LinearState` 分支跟踪 `synced_working` 感知工作槽轮转，并用 `synced_ckpt_pos` 去重下发绝对位置 `checkpoint_pos` 与 `checkpoint_slot` | 仅限既有 `LinearState` 分支 |
| **`attention/kda_attn.py`** | Prefill 换算 `offset = checkpoint_pos - begin` 传给 `kda_chunk_prefill`；非 MTP Decode 复用 `in/out_state_indices` 双槽 COW；MTP Decode 经 `kda_recoverssm_commit` 的 `boundary_state_indices`/`boundary_recovery_lens` 顺路导出 | 仅限 KDA 私有后端 |

## 参数与对齐约束

- **`kda_checkpoint_interval`**（默认 `256` token，`0` 表示关闭快照发布）：Prefill 与 Decode 共享同一对齐网格，避免不同长度请求产生碎片快照。开启时须为 `lcm(page_size, 16)` 的整数倍（同时满足 `PrefixManager` 整页哈希边界与 `laoyaoOps` `kda_chunk_prefill` `BC=16` 子块导出约束），在含 `LinearState` 组时 fail-fast 校验，不影响纯 Full/MLA 模型。
- **`kda_decode_snapshot_mode`**（默认 `latest_only`，可选 `periodic` / `off`）：仅由 `LinearStateGroup` 消费，决定 Decode 边界快照的保留方式。

## 批准入与可选快照分离（必选准入 / Best-Effort 快照）

```text
KVManager::prepare(items, target_pools, promotions):
  1. 必选准入（FCFS 截断，决定放行还是留在 WAITING 排队）：
     逐条汇总全部组件 missing_slots（+ L2 promote）：
       • Full / SWA : 报缺口页数
       • LinearState: 首步报 1 个工作槽，运行中恒报 0
     新 WAITING 请求先匹配前缀再与缺口一并跨组原子 try_reserve（不足自动淘汰 pins==0 缓存）；
     若仍不足，立即回滚释放刚加的 PrefixPin 与临时账本并截断（零副作用留在 WAITING）。

  2. 可选扩展（Best-Effort，仅作用于已放行的 0..admitted-1）：
     逐条回调各组件 plan_step_extra(begin, end)：
       • Full / SWA : 空操作
       • LinearState: Prefill 顺路导出或 Decode 边界 COW 轮转（仅用剩余池余量 try_reserve 1 槽）
     满池静默跳过并保持原地推进：绝不抢占在途请求、绝不挤占同批必选准入、绝不引发 OOM 或排队。
```

- **满并发保底**：准入始终仅按 `1` 个工作槽计费，满并发 `bs` 可 100% 占满物理池；缓存区全部 `pins == 0` 快照可被必选准入随时淘汰腾给新请求，同步计入 `InstanceMonitor` 可分配余量（[实例运行态观测](../monitor/instance-monitor.md)）。

## 三条零拷贝 / 顺路写入路径

### 1. Prefill 顺路导出（算子内零额外拷贝）

```mermaid
flowchart LR
    P["plan_step_extra(begin, end)"] -->|"ckpt_end = floor(end/I)*I"| CHK{"ckpt_end > begin\n且 (ckpt_end-begin)%16==0\n且未发布/无在途"}
    CHK -->|是 + 剩余余量预留 S_snap| REC["LinearStateRequestKV 登记\nstep_export(begin,end) = (ckpt_end, S_snap)"]
    CHK -->|否或满池| SKIP["跳过快照，正常 Prefill"]
    REC -->|"KvDeltaPlanner 下发 checkpoint_pos"| GPU["kda_causal_conv1d_prefill +\nkda_chunk_prefill 顺路写入 S_snap"]
    GPU -->|"confirm(end >= ckpt_end)"| PUB["发布 S_snap 进 PrefixManager\npins=0（立即可命中且可淘汰）"]
```

- 按 `(begin, end)` 索引一次性导出项，天然兼容 `max_in_flight_steps = 2` 多块 Chunked Prefill 重叠提交；失败或取消未达 `ckpt_end` 时随 `RequestKV::take_all_pages()` 自动回收 `S_snap`。
- 若 `PrefixManager` 已有该键或已有在途导出（同前缀去重），跳过重复分配与导出。

### 2. 非 MTP Decode（`K = 0`）：双槽 COW 轮转（图内零拷贝，稳态仍仅 1 槽/请求）

在非 `off` 模式下，请求在 `[(k-1)·I + 1, k·I]` 内全程仅 pin **1 个槽 `S1`** 原地更新；跨越边界 `begin = k·I`（例如第 `256 → 257` 步）时：

```mermaid
sequenceDiagram
    participant S as Scheduler / KVManager
    participant G as GPU Stream (Full CUDA Graph)
    participant PM as PrefixManager
    S->>G: Step 256 [255,256): working=S1 (in=S1, out=S1)
    Note over S: 双步重叠排 Step 257 [256,257)
    S->>S: best-effort 用剩余余量预留新工作槽 S2；轮转 restore_from=S1, working=S2
    S->>G: Step 257 [256,257): LinearStateDelta{working=S2, restore_from=S1}
    Note over G: 同一 CUDA Stream 顺序执行：Step 256 写 S1 → Step 257 图内读 S1 写 S2
    G-->>S: Step 256 回报 → confirm(256)
    S->>PM: 发布 S1@256（仍受 restore_from 引用保护，不可被淘汰）
    G-->>S: Step 257 回报 → confirm(257)
    S->>S: trim(257) 释放 restore_from=S1 → S1 变为 pins=0 可淘汰缓存
```

- **零 `kda_state_copy`、零 CUDA Graph 改动**：依赖 `laoyao_ops.kda_fused_decode` 原生支持 `in_state_indices != out_state_indices` 且已接入 `KdaBackend` Full CUDA Graph 回放路径。
- **异常与边界完备性**：
  - **Step 256 命中 EOS（Step 257 排空丢弃）**：`confirm(256)` 仍安全发布 `S1`，排空退场时释放 `S2` 与 `restore_from(S1)`，`S1` 以 `pins=0` 留存缓存；
  - **恰好在 Step 256 结束且未派发 Step 257**：`confirm(256, is_terminal=true)` 直接原地发布 `S1`（无后续写入覆写风险）；
  - **Step 256 失败或取消**：不触发 `confirm(256)`，`S1`/`S2` 均不发布并统一归还；
  - **`latest_only` 模式**：请求发布新边界（如 `512`）时，调用 `PrefixManager::evict_key()` 主动摘除本请求前一个旧边界（如 `256`）——若正被其他请求读取（`pins > 0`）则保留，无读者（`pins == 0`）则立即归还物理槽，确保单条长对话在缓存中仅占 1 份最新快照。

### 3. MTP Decode（`K > 0`）：持久单挂钩 + GPU 条件顺路导出（契合双步重叠）

MTP Decode 每步跳变 `commit_len ∈ [1, 1 + K]` 会直接跨过 `I` 网格（如 `252 → 257`），且双步重叠下无法预知第 `N` 步还是第 `N+1` 步真正跨过边界，因此不能使用 `WorkingRotate`，改由 `LinearStateRequestKV` 每请求持有至多 1 个持久 `pending_decode_ckpt {target_pos, slot}`：

- **控制面 Best-Effort 预配与去重下发**：`decode_mode != Off`、当前无 pending 且本步乐观上界 `end >= next_ckpt`（`next_ckpt = (confirmed_end / I + 1) * I`）时，尝试用剩余池余量预留 1 槽 `P_ckpt`（满池静默跳过）；`KvDeltaPlanner` 经 `synced_ckpt_pos` 去重后，随 `LinearStateDelta{checkpoint_pos=next_ckpt, checkpoint_slot=P_ckpt}` 下发**一次**并驻留 Worker 请求槽。
- **GPU 自治条件触发（同一次 `kda_recoverssm_commit` 零额外 launch）**：每步拒绝采样得到 `commit_len` 后，GPU 判定 `crossed = (gpu_seq_len < ckpt_pos) & (ckpt_pos <= gpu_seq_len + commit_len) & (ckpt_slot > 0)`，命中时传 `boundary_recovery_lens = ckpt_pos - gpu_seq_len` 与 `boundary_state_indices = ckpt_slot` 给副流 `kda_recoverssm_commit`，在同一核内先将精确的 `ckpt_pos` 状态（SSM + 3-tap Conv）写入 `P_ckpt`，再提交 `working_slot`；后续步因 `gpu_seq_len >= ckpt_pos` 永不重复覆写。
- **按实结账与异常完备性**：
  - 未达 `target_pos` 时 `pending_decode_ckpt` 保持等待；`confirm()` 达到 `confirmed_tokens >= target_pos` 时发布（同步遵守 `latest_only` 清理前一个旧点或 `periodic` 全留）并清空 pending；
  - EOS 中途截断若导致 `inputs.size() < target_pos`，不发布 `P_ckpt` 并在退出时由 `take_all_pages()` 自动回收；且仅当 `is_terminal && inputs.size() == confirmed_end` 时才允许终态原地发布工作槽，避免将已推进更远的工作槽误发给较早边界。

[请求账本](request-kv.md) · [前缀复用](prefix-manager.md) · [单步调度](../scheduler/scheduler-step.md) · [KvDeltaPlanner](../engine/kv-delta-planner.md) · [MTP 通用设计](../worker/mtp.md) · [DSpark 专有设计](../worker/dspark.md)
