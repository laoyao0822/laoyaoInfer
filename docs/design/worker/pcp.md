# Prefill Context Parallelism（PCP 长上下文并行）设计

> **这篇文档讲什么**：面向纯 Prefill 实例（`role = prefill`）的 Kimi K3.1 Pro 上下文并行（`cp_size > 1`，典型 8 卡 `DP=1, CP=8, TP=1, EP=8, kda_tp=8`）全链路架构，涵盖控制面分层收敛（`KVManager` 拓扑无关条带池、`Engine` 侧 Phase 1 `CpPlanner`）、Python Worker 高内聚执行模块（Zigzag 切分、MLA+DSA 页级 AllGatherKV、KDA-over-CP、Shared Experts Weight-AG、DSpark 尾部 Context-KV）以及异构 `PCP8 → DP8` NIXL PD 分离。  
> **核心设计**：将 `CP` 并行语义严格收敛在 `Engine`（拓扑翻译 + `CpPlanner`）与 Worker 内部，**绝不向 `Scheduler`、`KVManager`、`PhysicalPage`/`PoolMeta`、`PrefixManager` 与 `TransferPlanner` 泄漏 `cp` 概念**；在 `KVManager` 中引入拓扑无关的**多池条带轮询（`striped`）**，使逻辑页 `idx` 按 `pools[idx % N]` 精确归属单卡物理页（`8×` HBM 容量、单页 `page_size` 细粒度前缀缓存、零尾部空页浪费、与 Decode 物理页 1:1 字节全等）；全路径直调现有 `laoyaoOps` SM103 AOT 算子，零新 CUDA 核且全量兼容 4 个正交缓存精度开关。

---

## 配置契约与范围边界

### 1. 合法拓扑与 Fail-Fast 规则

- **旗舰 Prefill 拓扑**：`--role=prefill --dp_size=1 --cp_size=8 --tp_size=1 --ep_size=8`（`kda_tp_size = 0` 自动解析为 `max(tp_size, cp_size, ep_size) = 8`；同样支持 `cp_size ∈ {2, 4, 6, 8}`）。
- **`ParallelArgs` / `ServerArgs` 构造期 Fail-Fast**：
  1. `stage_ranks` 由 `dp_size * tp_size` 泛化为 `dp_size * cp_size * tp_size`（同 PP stage 总 rank 数）；`ep_size` 与 `resolved_kda_tp_size()` 须整除 `stage_ranks` 且被 `tp_size` 整除；
  2. 当 `cp_size > 1` 时，强制校验：
     - `role == InstanceRole::Prefill`（不支持 `hybrid` / `decode`）；
     - `tp_size == 1` 且 `pp_size == 1`；
     - `enable_cuda_graph == false`（Prefill 步不走 Decode Full CUDA Graph）；
     - `cp_size <= 8`（单机 NVLink 域内），且 `kda_tp_size` 与 `cp_size` / `ep_size` 嵌套兼容（典型 `kda_tp_size == cp_size == ep_size`）。
- **全缓存精度兼容**：与 vLLM PCP 写死 `576B FP8 + 68B MXFP4` 不同，本设计底层基于连续 `[mla_page | idx_page]` 字节页与拓扑无关条带池，原生支持全部 4 个正交精度选项（`kv_cache_dtype ∈ {bf16, fp8_e4m3, fp8_ds_mla}`、`indexer_kv_dtype ∈ {fp8_e4m3, mxfp4}`、`linear_state_dtype ∈ {fp32, bf16}`、`draft_kv_cache_dtype ∈ {bf16, fp8_e4m3}`）。

---

## 控制面与 Worker 端到端分层设计

```mermaid
flowchart TD
    subgraph CTRL["C++ 控制面（CP 语义严格收口在 Engine）"]
        TOPO["ParallelTopology\nEP / KDA-TP 组跨 (dp, cp, tp)"]
        BUILD["KVPoolBuilder\nFull -> CP 个有序池 + striped=true\nKDA  -> 1 全局池 (shard_size=CP)\nSWA  -> 1 共享小池 (窗口定额)"]
        KVM["KVManager（零 CP 概念）\n仅识别 striped: idx -> pools[idx % N]\nPrefixManager / BlockHash / L2 策略 0 改动"]
        CPP["StepPlanPipeline · Phase 1 CpPlanner\n产出可选 CpStepMeta (active_cp_size + padded_local_tokens)\n裁剪非 cp=0 的 sample"]
        RES["Phase 2 KvDeltaPlanner (按 striped 过滤本池页)\nPhase 3 EpMetaPlanner (直接读 cp_meta.padded_local_tokens)"]
        TOPO --> BUILD --> KVM --> CPP --> RES
    end

    subgraph WK["Python Worker（每个 CP rank 0..CP-1）"]
        PL["distributed/pcp_layout.py\n严格按 plan.cp_meta 切分本地 Zigzag Batch"]
        KDA["attention/kda_attn.py (69L)\nAG全局序 -> KDA Prefill(H/CP 头) + 边界快照\n-> o_proj + RS 回 Zigzag 序"]
        MLA["attention/pcp_mla_dsa.py (24L)\nHistory 页 AG + New Token AG\n仅落盘 g%CP==cp_rank -> 本地 TopK + Sparse MLA"]
        MOE["Block AttnRes + LatentMoE\nRouted MegaMoE 本地直跑\nShared Experts 走 Weight-AG (零激活通信)"]
        TAIL["末端收尾\n仅 gather 末位采样 hidden (rank 0)\n开 DSpark 时 gather 本 chunk aux_hidden 由 rank 0 写 SWA"]
        PL --> KDA --> MOE
        PL --> MLA --> MOE
        MOE --> TAIL
    end

    RES -->|"ExecutionPlan (+ optional cp_meta)"| PL
```

---

## 控制面设计：分层解耦与拓扑无关条带池

### 1. `Scheduler`：零设计改动
- 在调度器视角里，`DP=1, CP=8` 实例依然只是 **1 个 DP 域**（对外呈现 8× 聚合 KV 容量）。
- 请求路由、Chunked Prefill 切块、FCFS 准入、双步重叠（`max_in_flight_steps = 2`）、抢占和退场逻辑**完全不变**，无需挂载任何模型专属 PCP 调度器。

### 2. `KVManager`：拓扑无关的多池条带轮询（`striped`）
- **`PhysicalPage` / `PoolMeta` 不感知 `CP`**（[physical_page.h](../../../csrc/kv_manager/types/physical_page.h) 0 改动）。
- 仅在 `KVLayout`（[kv_layout.h](../../../csrc/kv_manager/kv_layout.h)）增加一个拓扑无关属性 `group_striped[g]`（默认 `false`），表达同一缓存组关联多个 HBM 物理池 `[P_0, ..., P_{N-1}]` 时的两种通用存储策略：
  - **`striped = false`（多池全写，原有）**：每个逻辑页向组内全部 HBM 池各领 1 块（面向 PP 流水线并行）；
  - **`striped = true`（条带轮询，新增）**：逻辑页 `idx` 只向单池 `pools[idx % N]` 领 1 块（面向 PCP 页级均分，容量线性扩为 `N×`，尾部零空页浪费）。
- **单点收口**：`PoolReserver` 提供 `slot_pools(group_id, group_pools, logical_idx)`，供 `KVManager::prepare_mandatory`、`KVManager::claim`（`allocate_targets`）与 `TieredMigrator::commit_promotions` 3 处统一调用；`GroupKV` 提供 `missing_slot_indices()` 返回缺口逻辑页号。
- **原生无损沿用（0 改动）**：
  - `PrefixManager` / `BlockHash`：每条前缀资源 `PrefixResource` 本身只保存 `{PhysicalPage{pool_cp[idx % N], page_id}}`，**保持单页 `page_size`（16 / 64）细粒度命中与精确单池淘汰**，避免 vLLM 将逻辑块粗化为 `block_size × CP`（512/1024）带来的尾部浪费与 `partial_hash_hits` 补丁；
  - `WatermarkLruPolicy` 与 `KvTransferPlanner`：按每项自身 `entry_page_pools` 降级进共享 DRAM，升迁时按 `idx % N` 准确迁回原归属 HBM 池，共享 DRAM 8 卡复用单份 `memfd`。

### 3. `Engine`：`CP` 语义的唯一拥有者
1. **`ParallelTopology`**：`ep_group_of(rank)` 泛化为固定 `pp` 下按 `stage_idx = (dp * cp_size + cp) * tp_size + tp` 划分，使 `EP` 与 `kda_tp` 组跨 `(dp, cp, tp)` 生效。
2. **`KVPoolBuilder`**：将并行拓扑翻译为拓扑无关的 `KVLayout` 与 `PoolBindingTable`：
   - **MLA + DSA (`Full`)**：为 `cp = 0..CP-1` 有序建 `CP` 个独立 HBM 池，设 `group_striped[g] = true`；
   - **KDA (`LinearState`, `shard_size = kda_tp = CP`)**：按 `stage_idx / shard_size` 跨 `CP` 合并为 **1 个全局 HBM 池**（与 Decode 端 `DP=8, kda_tp=8` 完全同构）；
   - **Draft SWA (`Swa`)**：跨 `CP` 合并为 **1 个副本共享 HBM 池**（`group_striped[g] = false`）。
3. **Phase 1 `CpPlanner`（`csrc/engine/planner/cp_planner.{h,cpp}`）**：
   - 按 [StepPlanPipeline](../engine/step-plan-pipeline.md) 的 `PlannerPhase::Topology` 挂载（仅 `cp_size > 1` 启用，`cp_size == 1` 或非 Prefill 步时 `ExecutionPlan::cp_meta = nullopt` 零开销）；
   - 按 Zigzag（DualChunkSwap）2×CP 镜像切分规则计算跨 CP 组对齐的 `padded_local_tokens = max_{r}(local_tokens[r])`（至少为 1），以纯标量可选元信息 `CpStepMeta{active_cp_size, padded_local_tokens}` 附着在 `ExecutionPlan` 上（与 `GraphStepMeta`、`EpStepMeta` 形态对称，不把 per-request `CpSegment` 暴露进通用执行计划或 `wire_codec`）；
   - 裁剪非 `cp_rank == 0` 卡的 `req.sample = false`；保留 `req.begin / req.end` 为规范全局区间供下游与 Worker 构造 `PcpStepLayout` 使用。
   - **Phase 2 `KvDeltaPlanner`**：仅依赖 `RankGroupBinding.striped`，对条带组跳过非本池页，每张 CP 卡仅收到自己归属的 `idx % CP == cp_rank` 物理页增量（块表宽度与 IPC 体积均降为 `1/CP`）。
   - **Phase 3 `EpMetaPlanner`**：直接消费 `rd.cp_meta->padded_local_tokens`（与消费 `rd.graph_meta->padded_tokens` 完全对称），**自身不耦合任何 Zigzag 公式**。
4. **`InstanceMonitor`**：对同属一个 `striped` 组的多个 HBM 池将 `free / total` 求和，使 `/load` 上报真实的 `8×` 聚合容量。

---

## 双向异构 `PCP8 ↔ DP8` NIXL PD 分离（零 sub-page、零 Gloo 同步）

在 [TransferPlanner](../../../csrc/kv_transfer/transfer_planner.cpp) 中仅做两处收敛即可原生打通双向 `P(DP=1, CP=8, TP=1, EP=8, kda_tp=8)` ↔ `D(DP=8, TP=1, EP=8, kda_tp=8)`（含 `P→D` `RequestHandoff` 与 `D→P` 多轮 `PrefixPull`）：

1. **`validate_compatible`**：对称放行 `src.cp_size == dst.cp_size || src.cp_size == 1 || dst.cp_size == 1`（要求双方 `page_size`、`pp_size`、`groups` 相同；拦截不匹配的 `CP=2 → CP=4`）；
2. **`CoordKey` 收敛为 `(pp_rank, shard_rank)`**，`shard_rank` 统一按 `stage_idx % shard_size` 计算（与 `KVPoolBuilder` 一致）；反向 `D→P` 时，`KVManager::claim` 自动对 `P` 侧条带组按 `idx % CP` 分配目标池并跳过 `P` 本地已有前缀页，实现 MLA/Idx `1→8` 条带扇出（含 `D` HiSparse `HostDRAM` → `P` `VRAM`）、KDA `8→8` 1:1（含 `D` L2 `HostDRAM` 零回迁直拉）与 Draft SWA `1→1` 直达 `P rank 0`。

由此三类缓存组自动走同一套匹配逻辑，`TransferManager` 与 `kv_transfer_service.proto` **0 改动**：

| 缓存组 | P 侧（`CP=8`）物理源 | D 侧（`DP=8`，归属域 `d`）目标 | 物理传输映射 |
| --- | --- | --- | --- |
| **MLA + DSA (`Full`)** | 逻辑页 `idx` 绑定单池 `pool_cp[idx % 8]`（仅位于 `P-rank = idx % 8`） | `d_pool_dp[d]`（位于 `D-rank = d`） | **8 网卡并行 1:1 直拉**：每张物理页字节 1:1 全等，零 sub-page 拆分 |
| **KDA (`LinearState`)** | 1 全局池，`shard_size = 8`，`shard_rank = cp_rank = 0..7` | 1 全局池，`shard_size = 8`，`shard_rank = dp_rank = 0..7` | **8 → 8 1:1 直拉**：完全同构，无需 Gloo 跨 DP 广播同步 |
| **Draft SWA (`Swa`)** | 1 共享池（副本去重取 `cp_rank = 0`） | `d_swa_pool[d]`（位于 `D-rank = d`） | **1 → 1 单源直拉**：从 `P-rank 0` 拉入 `D-rank = d` |

---

## Python Worker 高内聚模块设计

保持现有核心文件精简，新增 2 个专职模块、其余文件做最小扩展：

### 1. `distributed/pcp_layout.py`（Zigzag 布局与集合通信原语）
- 消费可选 `plan.cp_meta`（`active_cp_size`、`padded_local_tokens`），内部私有定义 `CpSegment` 并基于规范 `[begin, end)` 确定性构造全 CP 组 Zigzag 切分；
- 构造一次性的 GPU 索引表（`restore_idx`、`scatter_dst_idx`、`local_is_padding`）并暴露 4 个干净原语：
  - `partition_step_batch(global_batch, cp_meta) -> (local_batch, PcpStepLayout)`：切片本地 `input_ids / positions` 并尾部补零对齐到 `padded_local_tokens`，同时为全部有效行与尾部 padding 行构造完整双射 `scatter_dst_idx`（`int32[CP * P]`）；
  - `gather_to_global(local_x) -> global_x` / `gather_to_global_on_root(local_x, root_global_rank)` / `gather_selected_global_on_root(local_x, global_indices, root_global_rank)`：对 16B 对齐浮点激活直接走融合 Direct-Scatter 的 `lamport_all_gather(..., dst_row_indices=scatter_dst_idx)` 一步完成跨卡聚合与 Zigzag 还原（零 `index_select` 拷贝）；`uint8` 打包 KV 与定向 `dist.gather` 走常规还原路径；
  - `pack_to_cp(global_x) -> packed_x`：将规范全局序重排补零至 CP 打包序（供 KDA 在 `o_proj` 前按窄维 `local_d_proj` 重排，搬运量缩小 `H / local_d_proj` 倍，再交由 `cp_linear_reduce_scatter` 执行投影与归约散播）；
  - `gather_selected_global(local_x, global_indices)`：按需收集指定全局偏移的行（采样只收集各请求末位 token，避免全长 `[T, 7168]` 聚合）。
- `ParallelState` 新增 `cp_group` 与 `cp_all_gather` / `cp_reduce_scatter` / `cp_linear_reduce_scatter` / `kda_linear_reduce_scatter`（常规载荷走 Direct 3-Stage Lamport，超出 `stage_bytes` 的大载荷激活 AllGather 走 2-Lane TMA Ring + Direct-Scatter，投影+归约散播走融合 `laoyao_ops.gemm_reduce_scatter`），并将 `ep_group` / `kda_tp_group` 泛化为跨 `(dp, cp, tp)`。

### 2. `attention/pcp_mla_dsa.py`（页级 AllGatherKV 执行器）
由 `MlaDsaBackend` 在 `cp_size > 1` 时委派调用（不污染单卡/TP/DP 代码路径）：
- **压缩块表**：每张卡本地 `block_table` 宽度仅 `ceil(max_blocks_per_req / CP)`，本地槽 `m` 对应全局逻辑页 `g = m * CP + cp_rank`。
- **24 层共享单块逻辑页工作区**（按 `[mla_page | idx_page]` 连续字节页组织，与 `PhysicalKVPool` 零转置同构）：
  1. **History KV 物化**（PrefixCache 命中或前序 Chunk，`hist_len > 0`）：各卡按本卡归属页号从 `raw` 取出历史页 → 1 次 `cp_all_gather` + 重排，拼成连续逻辑页 `[0..hist_pages)`；
  2. **New KV 投影、聚合与按归属落盘**：各卡仅对本地 Zigzag token 执行合并 `in_proj` / `q_proj` 及 `dsa_fused_prologue` 写入紧凑行缓冲 `[padded_local, row_bytes]` → 1 次 `cp_all_gather` + `_restore_idx` 还原逻辑新 token → **仅将 `g % CP == cp_rank` 的新页写入本卡持久 `raw` 池**，同时将全部新 token 写入工作区 `[hist_len .. hist_len + new_len)`；
  3. **本地 Top-K + Sparse MLA**：对本地有效 Zigzag query 直接调用现有 `laoyao_ops.dsa_indexer_q_quant_fold` + `dsa_fused_mqa_topk_prefill`（利用其原生每行独立 `[cu_seqlen_ks[m], cu_seqlen_ke[m])` 因果区间，天然支持非连续 Zigzag query）→ `sparse_mla_fwd` → `mla_value_gate` → `o_proj`。**全程零新 CUDA 核**。

### 3. KDA / MoE / Shared Experts / Draft SWA 适配
- **KDA（`attention/kda_attn.py`）**：直接复用 `kda_tp_size = CP`（每卡 `H / CP = 12` 头）。前向走 `pcp_layout.gather_to_global`（融合 Direct-Scatter 一步出规范全局序）→ 现有 `kda_causal_conv1d_prefill` + `kda_chunk_prefill`（原样支持 `checkpoint_offsets` / `checkpoint_state_indices` 边界快照导出，无缝兼容 KDA 前缀缓存）→ `pcp_layout.pack_to_cp`（在窄维 `local_d_proj = 1536` 上重排，较 `o_proj` 后 `7168` 维少搬运 4.67×）→ `cp_linear_reduce_scatter`（输出超 `stage_bytes` 自动走融合 `gemm_reduce_scatter`，零 `[CP*P, 7168]` 中间物化）。
- **Block AttnRes 与 Routed MoE**：严格 token-wise / 本地路由，直接吃本地 Zigzag `hidden_states` 零改动运行（激活显存 `1/CP`）；`ModelRunner` 在 `role = prefill` 或 `cp_size > 1` 时默认按单 chunk 本地 token 上限（最高 `4096`，覆盖 `PCP8 chunk=32768`）分配 `mxfp4_mega_moe` 对称缓冲，避免默认 `512` 上限导致的逐层多次切分启动。
- **Shared Experts（`layers/latent_moe.py` & `worker/forward_context.py`）**：启动期预转置共享专家 `_w_down_t` 并绑定全层复用的静态 Weight-AG 输出缓冲；KDA 层在 Prefill 且 `4 * t_ep >= I_local` 时通过 `ForwardContext` 副流预取钩子，将共享专家 Weight-AG 提前到 KDA 纯计算窗口内并发执行（ReduceScatter 前汇合避免复用通信缓冲竞争）；MLA+DSA 层与 Decode 路径不启用跨层预取（避免与密集 MLA 算力互抢 SM），严格按 `2 * t_ep > 3 * I_local` 在 MoE 入口与 `_route_and_down` 并发执行 Weight-AG 或切换 Token-AG 副流重叠。
- **Draft SWA（`spec_decode/dspark_runner.py` & `kv_pool/pool_store.py`）**：
  - `KVPoolStore` 保持全部 CP rank 对称上报 `WorkerSpec`（不破坏 `KVPoolBuilder` 对称校验），同时在 `cp_size > 1` 时将 `CacheGroupKind.SWA` 池按滑窗实际需求独立定额（`max(max_reqs * ceil((window + 16) / page_size), max_blocks_per_req)`），既留足并发与前缀缓存空间，又把省下的 HBM 全部释放给 `8×` MLA 条带池；
  - `DSparkSpeculator::select_prefill_context_indices` 按每条请求的 `prompt_len` 尾部滑窗（`[prompt_len - window, prompt_len)`）与本步 KDA checkpoint 滑窗（`[ckpt_pos - window, ckpt_pos)`）筛选有效 token 子集：前序无窗口重叠 chunk 直接跳过 `aux_hidden` 分配、跨卡聚合与 5 层投影；部分重叠 chunk 通过 `gather_selected_global_on_root` 仅将有效尾部行聚合至 `cp_rank = 0` 写入 SWA Context-KV，L2 搬运与 PD 导出均以 `cp_rank = 0` 为唯一权威源。

---

返回 [Python GPU Worker 总览](gpu-worker.md) · [HiSparse 分层稀疏 KV 卸载](hisparse.md) · [StepPlanPipeline](../engine/step-plan-pipeline.md) · [执行计划协议](../engine/execution-plan.md) · [KV Cache 总体设计](../kv_manager/kv-cache.md) · [跨实例 KV 传输](../kv_transfer/kv-transfer.md) · [KDA 独立 TP 并行](kda-over-ep.md)
