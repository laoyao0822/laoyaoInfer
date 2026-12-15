# HiSparse 分层稀疏注意力 KV 卸载设计

> **这篇文档讲什么**：面向超长上下文（128K–1M）大并发解码场景（旗舰拓扑 `DP=8, TP=1, EP=8, kda_tp=8` + DSpark-5 MTP `K=7` + Full Decode CUDA Graph）的 Kimi K3.1 Pro 分层稀疏 KV 架构，涵盖控制面 `HostDRAM` 主池极简泛化、NUMA-local HugeTLB 物理池、异构 `PCP8 → DP8 HiSparse` 零 sub-page NIXL PD 分离、Python Worker 双缓存组拆分与高内聚 `HiSparseMlaExecutor`（3 页环形 Active Tail + Token 级 LRU Hot Cache），以及 `laoyaoOps` GPU 零拷贝 UVA 算子契约。  
> **核心设计**：利用 `laoyaoInfer` 原生按缓存组独立的 Layer-First `PhysicalKVPool` 架构，将 `MlaDsaAttention` 统一拆分为 **`MLA_KV`** 与 **`INDEXER_K`** 两个独立 `CacheGroupKind::Full` 缓存组；HiSparse 模式下 `INDEXER_K` 100% 常驻 GPU HBM，`MLA_KV` 以 NUMA-local HugeTLB `HostDRAM` 为权威主池（`KVPoolMap` 自动推导 `is_host_primary`，无需向 `Scheduler` / `PrefixManager` / `WatermarkLruPolicy` 泄漏 HiSparse 概念）；Worker 侧以单一连续 GPU Slab 承载 `3` 页环形 Active Tail 与 Token 级 LRU Hot Cache，在 Full CUDA Graph 内由 GPU 零拷贝 UVA 拉取缺失 token 后单次执行 `sparse_mla_fwd`（零 `merge_attn_states`、零 C++ Resident Coordinator）。

---

## 配置契约与合法边界

### 1. 启动参数与默认推导

- **`EngineArgs` / `WorkerConfig` 新增正交参数**：
  - `--enable_hisparse`（`bool`，默认 `false`）：启用 HiSparse 分层稀疏 MLA KV 卸载；
  - `--hisparse_host_pool_gb`（`double`，开启 HiSparse 时须 `> 0`）：单 DP 域为 `MLA_KV` 分配的 NUMA-local HostDRAM 主池容量（GiB，如 8× B300 单卡 250 GiB → 单机 2 TB）；
  - `--hisparse_hot_tokens_per_req`（`size_t`，默认 `0` 自动推导）：每条活跃请求在 GPU Slab 中保有的 Token 级 LRU Hot Cache 槽位数；为 `0` 时按 `(max_decode_query_len + 1) * index_topk` 自动推导（纯 Decode `q=1` 时为 `4096`，MTP `K=7` `q=8` 时为 `18,432`，上限 `32,768` 适配 `int16` LRU 槽位）。
- **与 L2 降级缓存的协同**：`--hisparse_host_pool_gb` 专用于 HiSparse 的 `MLA_KV` NUMA-local HostDRAM 主池；`--dram_kv_gb` / `--enable_watermark` 可与之正交开启，专供 HBM 侧的 `KDA LinearState` 与 `DSpark SWA` 冷会话异步降级至整机共享 L2 HostDRAM，避免 KDA/SWA 率先淘汰拖累 HiSparse 主池的数千会话留存。

### 2. Fail-Fast 校验规则

在 `ServerArgs` 与 `ModelRunner` 初始化期严格校验，违反即拒绝启动：
1. 模型必须启用 DSA 稀疏注意力（`has_dsa == true` 且 `index_topk > 0`）；
2. `role` 须为 `decode`（旗舰 PD 分离生产路径）或 `hybrid`（支持单机 Eager Prefill + Full CG Decode 联调）；禁止 `role == prefill` 或 `cp_size > 1`；
3. `pp_size == 1`；
4. `hisparse_host_pool_gb > 0` 且 `max_decode_query_len * index_topk <= hisparse_hot_tokens_per_req <= 32768`（同时校验 `hisparse_resolve_residency` 所需动态 Shared Memory 不超过设备上限，SM103 为 228 KiB）；
5. `page_size >= max_decode_query_len`（确保单步 MTP 试探写入跨页不超过 1 次，维持 3 页环形 Active Tail 互斥不变式）；
6. **全缓存精度正交兼容**：底层按行字节搬运（`row_bytes % 16 == 0`），原生支持全部 `kv_cache_dtype ∈ {bf16, fp8_e4m3, fp8_ds_mla}`、`indexer_kv_dtype ∈ {fp8_e4m3, mxfp4}`、`linear_state_dtype ∈ {fp32, bf16}` 与 `draft_kv_cache_dtype ∈ {bf16, fp8_e4m3}`。

---

## 总体架构与概念收敛

```mermaid
flowchart TD
    subgraph CTRL["C++ 控制面（仅泛化 HostDRAM 主池，Scheduler / PrefixManager 0 侵入）"]
        WS["WorkerSpec\n上报 numa_node + 双组:\nG0: MLA_KV (仅 HostDRAM 池)\nG1: INDEXER_K (仅 HBM 池)\nG2: KDA (HBM) / G3: SWA (HBM)"]
        KPB["KVPoolBuilder\n无 HBM 的 HostDRAM 组自动判为主池\n按 (dp, pp) 建每域私有 NUMA-local memfd\nSharedMemoryRegion 用 mbind 绑 GPU 本地 NUMA"]
        KVM["KVManager / KVPoolMap\nalloc_pools_of: 有 HBM 取 HBM，否则取 HostDRAM\nTieredMigrator 跳过 HostDRAM 主池升迁\nPrefixManager / WatermarkLruPolicy 原生生效"]
        DP["DomainPlacement & KvDeltaPlanner\nprimary_pools(dp) 收录 HostDRAM 主池\nbinding.is_primary 下发 HostDRAM PageId 增量"]
        TP["TransferPlanner (0 sub-page)\nP(8卡 striped VRAM) -> D(dp 本地 NIC -> HostDRAM)\nP(8卡 striped VRAM) -> D(dp 本地 NIC -> HBM Indexer)"]
        WS --> KPB --> KVM --> DP
        KPB --> TP
    end

    subgraph WK["Python Worker · attention/hisparse_mla.py（100% 统一单图 Full CUDA Graph）"]
        PRE["Pre-Replay (仅新导入请求)\nNIXL 新导入请求: H2D 恢复末 2 页进 Active Tail\n稳态步零宿主预处理"]
        CG["统一 Decode Full CUDA Graph\n0. 图内派生 host_block_table / tail_min_page / tail_slot_map\n1. dsa_fused_prologue: 新 MLA->Active Tail, 新 Idx->HBM\n2. Indexer 读 HBM idx_cache -> logical_topk\n3. hisparse_resolve_residency: 判 3页 Tail -> 查/更 LRU Hot\n4. hisparse_gather_compact: 零拷贝 UVA 拉 Miss 到 Hot\n5. sparse_mla_fwd: 单次前向通读 Tail + Hot 同块 Slab\n6. 采样后图内分叉 _d2h_stream: 单核 GPU UVA 镜像 accepted 行到 HostDRAM (∥ Draft)"]
        PRE --> CG
    end

    DP -->|"ExecutionPlan (HostDRAM PageId + HBM PageId)"| PRE
```

### 核心收敛点（对比通用 HMA 方案）

| 维度 | 传统统一 HMA 块池方案（如 vLLM） | `laoyaoInfer` 概念收敛方案 |
|---|---|---|
| **异构页大小与对齐** | 所有层挤进同一 `BLHNC` 块池，被迫引入 `lcm` 块大小膨胀、`4608B` spread-padding、4×6 vs 1×24 hot-group 切分与 Mamba 专用池特判 | 各 `CacheGroup` 原生独立 Layer-First 池，`MLA_KV` / `INDEXER_K` / `KDA` / `SWA` 各按真实页字节分配，**零 LCM 膨胀、零 spread-padding** |
| **控制面常驻管理** | 需要 `HiSparseCoordinator`、`BlockPool.unpin_blocks`、`_reuse_watchers`、中间淘汰层级、`ResidencyUpdate` IPC 与 `max_import_promote_pages` | 控制面零 Resident 状态机；Worker 侧用 **3 页环形 Active Tail + Token 级 LRU Hot Cache** 自治，NIXL 导入恒定仅恢复末 2 页（`< 2 MB/req`） |
| **跨实例 NIXL P/D** | 需额外维护 sub-block ratio、packed-row 展开与跨步描述符 | P/D 统一拆 `MLA_KV` + `INDEXER_K` 双组，字节几何 1:1 全等，且每 DP 域独立 NUMA HostDRAM 池，**8 网卡并行直写零 sub-page** |
| **MTP 拒收与热缓存一致性** | 需步后执行 `hisparse_invalidate_written_slots` 清理被覆盖的 Hot 槽 | 3 页环形 Active Tail 严格隔离未提交试探写，`< cur_page - 1` 的 Host 页永久不可变，**Hot Cache 永不脏、无需失效核** |

---

## C++ 控制面设计：零侵入泛化 `HostDRAM` 主池与 NUMA 亲和

### 1. `KVPoolMap` 自动推导 `is_host_primary`（`KVLayout` 零新增字段）

在 [kv_layout.h](../../../csrc/kv_manager/kv_layout.h) / [kv_layout.cpp](../../../csrc/kv_manager/kv_layout.cpp) 中，缓存组是否以 `HostDRAM` 为主池完全由 `(group_pools, pool_metas)` 确定性推导，不新增额外配置字段：
- 对每个缓存组 `g`：
  - 若 `group_pools[g]` 包含至少一个 `PoolTier::DeviceHBM` 池：`alloc_group_pools_[g]` 仅收录其 `DeviceHBM` 池，`is_host_primary(g) == false`（关联的 `HostDRAM` 池为 L2 降级目标）；
  - 若 `group_pools[g]` **全部为 `PoolTier::HostDRAM` 池**：`alloc_group_pools_[g]` 收录这些 `HostDRAM` 池，`is_host_primary(g) == true`。
- **单点派生联动**：
  - **`TieredMigrator` 与 `WatermarkLruPolicy`**（[tiered_migrator.cpp](../../../csrc/kv_manager/tiered_migrator.cpp)、[lru_policy.cpp](../../../csrc/kv_manager/prefix_manager/eviction_policy/lru_policy.cpp)）：`collect_promotions` 对 `is_host_primary(g)` 的组直接跳过，不再将 `HostDRAM` 主池页强行升迁到 HBM；`WatermarkLruPolicy` 仅对 L2 `HostDRAM`（`!is_host_primary`）执行水位 Drop、仅对带 `demote_pool` 的 HBM 池（如 `KDA` / `SWA`）执行水位 Demote，而无下层 L2 的 `MLA_KV` 主池与 `INDEXER_K` 走按需 O(1) 满池淘汰，吃满 100% 容量且不早于 MLA 误删前缀。
  - **`PrefixManager` / `KVAllocator` / `Scheduler`**：`PrefixResource` 与 `RequestKV` 本身完全 tier 无关，**0 架构改动**即可在 TB 级 HostDRAM 主池上原生享有前缀缓存命中、引用计数与水位淘汰。

### 2. `KVPoolBuilder` 与 NUMA-local `SharedMemoryRegion`

在 [kv_pool_builder.cpp](../../../csrc/engine/topology/kv_pool_builder.cpp) 与 [shared_memory_region.cpp](../../../csrc/engine/worker_channel/shared_memory_region.cpp) 中做三处精准泛化：
1. **放行纯 `HostDRAM` 组**：`validate_worker_spec` 将“每组必须有 `DeviceHBM` 池”放宽为“每组至少有一个主存储池（`DeviceHBM` 或 `HostDRAM`）”。
2. **区分 L2 共享池与 `HostDRAM` 主池的归并域**：
   - 若组内同时存在 `DeviceHBM` 与 `HostDRAM` 池（传统 L2 降级）：沿用现有逻辑，将 `HostDRAM` 合并为整机唯一共享池并挂接 `demote_pool`；
   - 若组内仅有 `HostDRAM` 池（`is_host_primary`）：按与 `DeviceHBM` 完全相同的 `(group_dp_base, pp, cp_key, global_group_sig)` 建池——在 `DP=8, TP=1` 下产出 **8 个每 DP 域私有的 `HostDRAM` 池**（`domain_id = dp, domain_count = 1, demote_pool = nullopt`）；在 `DP=4, TP=2` 下每 DP 域 2 张 TP 卡通过 `tp_shared = true` 共享同域 1 份 `memfd`。
3. **NUMA-local 物理页绑定**：
   - `WorkerSpec` 新增可选标量 `numa_node`（`int32`，默认 `-1`，Worker 启动时通过当前 GPU 的 PCI Bus ID 读取 `/sys/bus/pci/devices/<bdf>/numa_node` 上报）；
   - `SharedRegionSpec` 携带归属 `numa_node`；`SharedMemoryRegion::create()` 在 `mmap` 后、`prefault_region()` 触页前通过 Linux `syscall(SYS_mbind, base, alloc_bytes, MPOL_BIND, ...)` 绑定目标 NUMA 节点（零 `libnuma` 外部依赖，同时支持 4 KiB 常规页与 2 MiB / 1 GiB `MFD_HUGETLB` 大页），确保每张 GPU 对本域 HostDRAM 的零拷贝 UVA 读取 100% 走本地 PCIe / NVLink-C2C，杜绝跨 NUMA 带宽悬崖。

### 3. `DomainPlacement`、`KvDeltaPlanner` 与 `InstanceMonitor`

- **`DomainPlacement` 与 `DpRouter`**（[domain_placement.cpp](../../../csrc/scheduler/routing/domain_placement.cpp)、[dp_router.cpp](../../../csrc/scheduler/routing/dp_router.cpp)）：`PoolMeta` 新增 `is_host_primary` 标记及统一谓词 `is_primary()`（`DeviceHBM` 池或 `is_host_primary` 的 `HostDRAM` 池为 `true`，L2 降级 `HostDRAM` 池为 `false`）；`DomainPlacement` 按 `meta.is_primary()` 归集各域主池并全部写入 `allowed_pools`，`DpRouter` 在全部域主池命中均为 0 且配置了 L2 时自动探测 `allowed_pools`，使 KDA/SWA 降级到 L2 后仍精准路由回持有 `MLA_KV` + `INDEXER_K` 的归属 DP 域。
- **`KvDeltaPlanner`**（[kv_delta_planner.cpp](../../../csrc/engine/planner/kv_delta_planner.cpp)）：`RankGroupBinding` 记录 `bool is_primary`；`diff()` 过滤条件由 `binding.tier != PoolTier::DeviceHBM` 收敛为 `!binding.is_primary`，使 Worker 自动收到 `MLA_KV` 的 HostDRAM `PageId` 增量。
- **`InstanceMonitor`**（[instance_monitor.cpp](../../../csrc/monitor/instance_monitor.cpp)）：`dram_free_pages / dram_total_pages` 继续汇总全机 DRAM 容量；按 `meta.is_primary()` 同时将 `HostDRAM` 主池纳入该 DP 域瓶颈水位评估，避免 `DpRouter` 与 `/load` 忽略 HostDRAM 主池满载。

---

## 异构 `PCP8 → DP8 HiSparse` NIXL PD 分离（零 sub-page、8× 并行 NIC）

由于 P 侧（`PCP8`）与 D 侧（`DP8 HiSparse`）均将 `MlaDsaAttention` 拆分为 `MLA_KV` + `INDEXER_K` 两个独立 `CacheGroupKind::Full` 组，双边 `groups` 与各组 `page_bytes_per_layer` **严格 1:1 全等**：

| 缓存组 | P 侧（`DP=1, CP=8, EP=8, kda_tp=8`）物理源 | D 侧（`DP=8, EP=8, kda_tp=8` HiSparse，域 `d`）物理目标 | 物理传输映射 |
| --- | --- | --- | --- |
| **`MLA_KV` (`Full`)** | 8 个条带 HBM 池 `pool_cp[idx % 8]`（VRAM） | 域 `d` 私有 NUMA-local `HostDRAM` 主池（DRAM） | **8 网卡并行 `VRAM → DRAM` 直拉**：每张物理页字节 1:1 全等，经域 `d` 本地 NIC 直写 HostDRAM，零 sub-page、零 rank-0 汇聚 |
| **`INDEXER_K` (`Full`)** | 8 个条带 HBM 池 `pool_cp[idx % 8]`（VRAM） | 域 `d` HBM 池（VRAM） | **8 网卡并行 `VRAM → VRAM` 直拉**：字节 1:1 全等 |
| **`KDA` (`LinearState`)** | 1 全局 HBM 池，`shard_size = 8`（VRAM） | 1 全局 HBM 池，`shard_size = 8`（VRAM） | **8 → 8 1:1 直拉**：完全同构，0 改动 |
| **`DSpark SWA` (`Swa`)** | 1 共享 HBM 池，取 `cp_rank = 0`（VRAM） | 域 `d` HBM 池（VRAM） | **1 → 1 单源直拉**：0 改动 |

- **`TransferPlanner` 与 `TransferManager`**：`TransferPlanner::plan()` 已原生支持 `DeviceHBM ↔ HostDRAM` 与 `src.cp_size > 1 → dst.cp_size == 1`；每 DP 域拥有独立 `global_pool_id` 后，`collect_pool_regions` 天然将 `pool_dp[d]` 绑定到 rank `d` 本地网卡，**零特殊分支**。
- **`NixlTransferBackend`**（[nixl_backend.py](../../../python/laoyao_infer/kv_transfer/nixl_backend.py)）：`execute_batch` 已原生按 `(local_tier, remote_tier)` 并行提交 `VRAM←VRAM` 与 `DRAM←VRAM`；针对单卡超大 HostDRAM（如 250 GiB），支持按 64 GiB 分段注册 NIXL MR（与 `SharedPinnedBuffer` 的 64 GiB `cudaHostRegister` 分段一致），规避底层 IB/UCX 单 MR 尺寸上限。

---

## Python Worker 高内聚模块设计

### 1. `AttentionBackend` 多子池接口与 `MlaDsaBackend` 双组拆分

- **接口泛化**（[base.py](../../../python/laoyao_infer/attention/base.py)、[model_runner.py](../../../python/laoyao_infer/worker/model_runner.py)）：
  - `AttentionLayerBase` / `AttentionBackend` 扩展多组声明接口 `cache_group_specs()`、`group_pool_specs(page_size)`、`init_pools(pools, ...)` 与 `apply_deltas(sub_idx, deltas)`；默认实现单组透传，现有 `KdaBackend`、`PagedGqaBackend`、`DraftSwaAttnBackend` **零改动**。
  - `MlaDsaBackend`（当 `has_dsa == True`）声明 2 个 `GroupPoolSpec`：
    - Sub-group 0：`MLA_KV`（`page_bytes = align16(page_size * mla_row_bytes)`，`primary_tier = HOST_DRAM if hisparse else DEVICE_HBM`）；
    - Sub-group 1：`INDEXER_K`（`page_bytes = align16(page_size * idx_row_bytes)`，`primary_tier = DEVICE_HBM`）。
  - `PcpMlaDsaExecutor`（[pcp_mla_dsa.py](../../../python/laoyao_infer/attention/pcp_mla_dsa.py)）：前向通信保持将 `[mla_row | idx_row]` 打包做单次 `cp_all_gather`（性能不变），仅持久化回写时分别写入 `mla_raw_pools` 与 `idx_raw_pools`。

### 2. `KVPoolStore` 协同定容与 `SharedPinnedBuffer` UVA 映射

- **`SharedPinnedBuffer`**（[host_memory.py](../../../python/laoyao_infer/kv_pool/host_memory.py)）：新增 `mapped: bool = False`，HiSparse 主池开启 `cudaHostRegister(addr, size, 0x02)`（`cudaHostRegisterMapped`），并在注册后调 `cudaPointerGetAttributes` 做 Fail-Fast 断言，确保 GPU Warp 可直接零拷贝 UVA 访问。
- **统一 0 号 Padding Sink（`page_offset = 1`）**：`HostDRAM` 主池同样预留 1 个 0 号 sink 页（250 GiB 中仅占 ~864 KiB），使 `host_block_table` 与 HBM `block_table` 共享完全一致的 `0 = 无效页、1..N = page_id + 1` 编址约定，零 off-by-one 分歧。
- **精准定容规则**（[pool_store.py](../../../python/laoyao_infer/kv_pool/pool_store.py)）：
  1. `MlaDsaBackend.profile_workspace_bytes()` 预先计入 `HiSparse GPU Slab`（`max_reqs * (3 + hot_blocks_per_req) + 1` 页）与片上 LRU 元数据张量（`dgi`、`lru_slots`、`host_block_table`），在 HBM 摸底阶段精确扣除；
  2. `MLA_KV`（`primary_tier = HOST_DRAM`）不占用 HBM 页预算，直接按 `--hisparse_host_pool_gb` 折算 `N_host` 块上报纯 `HostDRAM` `LocalPoolSpec`；
  3. 剩余 HBM 先预留 `KDA` / `DSpark SWA` 活跃保底下界，再优先满足 `INDEXER_K` 至 `min(avail_hbm_blocks, N_host)`（与 HostDRAM `MLA_KV` 精确 1:1 匹配），最后将**全部剩余 HBM 回流给 `KDA` 与 `DSpark SWA`**（自动模式按单卡每全局会话配比 `kda_bpb : (2 * win_pages / dp_span) * swa_bpb` 切分，消除截断浪费）；
  4. 开启 `--dram_kv_gb` + `--enable_watermark` 时，`INDEXER_K` 始终常驻 HBM 供 TopK 直读、绝不建 L2 降级池，将整机共享 L2 HostDRAM 按每冷会话权重（`KDA = 1` 槽，`SWA = ceil(window_tokens / page_size)` 页）精确配平给 `KDA` + `SWA`，避免紧 HBM 场景下退化为 1:1:1 均分并拖垮多轮留存。

#### 8× B300 容量核算示例（`DP=8, TP=1, EP=8, kda_tp=8, K=7, page_size=64, fp8_e4m3 + mxfp4`）

| 介质与池 | 单卡配置与公式 | 单卡容量 | 8 卡单机容量 |
| --- | --- | ---: | ---: |
| **HostDRAM · `MLA_KV`** | `250 GiB` HugeTLB（`24L × 576B = 13.8 KB/tok`） | **~19.4M tok** | **~155M tok** |
| **HBM · `HiSparse GPU Slab`** | `BS=128`, `hot=18,432 + 3×64` tok/req | `32.9 GiB`（`BS=64`: `16.5 GiB`） | — |
| **HBM · `INDEXER_K`** | `24L × 68B = 1.63 KB/tok`，匹配 ~19M tok | `31.0 GiB` | **~152M tok** |
| **HBM · `KDA` + `DSpark SWA`** | `128 req`（KDA ~3–6 GiB + SWA ~1.4 GiB） | `~4.4–7.4 GiB` | — |
| **单卡 HBM 合计** | 80 GiB 可用 HBM 内留足 ~10 GiB 激活余量 | **~68–71 GiB** | **支持 128 并发 100K–1M Decode** |

### 3. 专职模块 `attention/hisparse_mla.py`（`HiSparseMlaExecutor`）

与 [pcp_mla_dsa.py](../../../python/laoyao_infer/attention/pcp_mla_dsa.py) 保持对称高内聚设计，由 `MlaDsaBackend` 在 HiSparse 模式下委派调用，不污染常规 HBM MLA 代码路径。

#### 单一连续 GPU Slab 布局
为全部 24 层 MLA 分配单块 Layer-First HBM 张量：
- `gpu_mla_slab[l]`：`[total_gpu_blocks, page_size, mla_row_bytes]` `uint8`（`total_gpu_blocks = 1 + max_reqs * (3 + hot_blocks_per_req)`，slot `0` 为 padding sink）；
- 对每个请求槽位 `s ∈ [1..max_reqs]` 静态绑定两段互不重叠的块号（同基址、同步幅）：
  1. **`tail_gpu_blocks[s, 0..2]`**：3 页环形可写 Active Tail，逻辑页 `g` 映射至 `tail_gpu_blocks[s, g % 3]`；
  2. **`hot_block_table[s, 0..hot_blocks_per_req-1]`**：固定 `hot_size` 槽位的 Token 级 LRU Hot Cache；
- 每层维护持久化片上 LRU 状态：`dgi[l]`（`int32 [max_reqs + 1, hot_size]`，初值 `-1`）与 `lru_slots[l]`（`int16 [max_reqs + 1, hot_size]`，初值 `0..hot_size-1`）。

#### 3 页环形 Active Tail 与 MTP `K=7` 零脏数据不变式
设步初某请求已提交长度为 `L`，`cur_page = (L - 1) // page_size`，`tail_min_page = max(0, cur_page - 1)`，本步 MTP 验证 `q <= page_size` 个连续位置 `[L, L + q)`：
1. **读/写槽严格互斥**：本步写入仅涉及 `cur_page` 与至多 `cur_page + 1`；在模 3 环形缓冲中，`cur_page - 1`、`cur_page`、`cur_page + 1` 占据 3 个互不相同的物理槽，Prologue 写入绝不覆盖当前步仍要读取的 `cur_page - 1`；
2. **Host 页永久不可变**：所有逻辑页 `< cur_page - 1` 均在至少 `page_size` 个 token 之前完成提交并已 D2H 落盘至 HostDRAM，后续任何 MTP 拒收与重算只发生在 `[cur_page, cur_page + 1]`，绝不覆写 `< cur_page - 1` 的 HostDRAM 页；
3. **Hot Cache 永不产生脏槽**：`hisparse_resolve_residency` 优先命中 `logical_page >= tail_min_page` 的 Active Tail，只将 `< tail_min_page` 的已提交不可变 Host token 载入 Hot Cache。由此彻底消除 MTP 拒收导致的热缓存失效需求（仅在 `CLEANUP` 释放 `req_slot` 时清零 `dgi[:, s] = -1`、重置 `lru_slots[:, s]`）。

#### 步生命周期（100% Full Decode CUDA Graph 闭环）
1. **NIXL 导入初始化（首次调度该 `req_slot` 前，Eager）**：
   - 计算 `last_page = (prompt_len - 1) // page_size`、`tail_lo = max(0, last_page - 1)`；
   - 经现有 `copy_kv_pages`（`cuMemcpyBatchAsync_v2`）在 `_h2d_stream` 上仅 H2D 恢复末 `<= 2` 页 `[tail_lo, last_page]` 至 `tail_gpu_blocks[s, p % 3]`（`<= 1.7 MB/req`，`< 20 µs`），并在前向开始前等待该事件。
2. **图内元数据派生（100% CUDA Graph 内部，零 Host Sync）**：
   - `derive_graph_metadata` 在图内直接按静态 `req_slots` 与 `positions` 刷新 `_cg_idx_slot_mapping` / `_cg_idx_block_table`（HBM `INDEXER_K`）、`tail_min_page`、`tail_slot_mapping` 与 `_cg_tok_req_slots`（padding 行填 `-1`，`valid_tokens = None` 核内按 `tok_req_slots < 0` 自动跳过）；`hisparse_resolve_residency` 直接按 `req_slot` 索引 `backend.block_table`，跳过冗余的 `_cg_block_table` 分配与每步 `index_select` 拷贝。
3. **Full Decode CUDA Graph 主体（24 层 MLA+DSA）**：
   - `dsa_fused_prologue`：新 MLA 写入 `gpu_mla_slab[l]`（落入 Active Tail），新 Indexer K 写入 HBM `idx_cache[l]`；
   - `q_proj` 后通过 `ctx.fork_join` 双流重叠：
     - 主流顺序执行 Indexer 打分 + `dsa_topk_select` → `laoyao_ops.hisparse_resolve_residency` → `laoyao_ops.hisparse_gather_compact`（统一路径，不再为 `seq_len <= index_topk` 分叉到 `dense_mla_fwd`）；
     - 副流 `_aux_stream` 并行执行 `W_UK` 吸收 `bmm` + `mla_q_concat_quant` → `q_mla`，完全隐藏查询制备延迟（常规 HBM DSA Decode 同享该双流重叠）；
   - `laoyao_ops.sparse_mla_fwd(q_mla, gpu_mla_slab[l], phys_topk, valid_counts=valid_counts, ...)` → `mla_value_gate` → `o_proj`。
4. **GPU 驱动单核 UVA 异步镜像（`kernels/hisparse_mirror.py`，零 `.tolist()`、零 Host Sync）**：
   - 紧接 `dspark_rejection_sample` 之后，直接读取设备侧 `req_slots`、`seq_len_before` 与 `commit_lens`，在 `_d2h_stream` 上发射**单次**跨全部 24 层的 GPU UVA 写入核 `mirror_decode_rows_uva`（仅 `tp_rank == 0` 写入共享 `memfd`，核内自动跳过 `q_i >= commit_len` 的被拒草稿行与槽 0 padding）；
   - 在统一单图 Decode 下直接作为图内分叉流与 Draft 并行并在图尾汇回主流（关键路径零新增延迟，且保证在 `AsyncOutputSender` 发送 `WorkerOutput` / `KVManager::confirm()` 发布新满页前 100% 落盘 HostDRAM）；Eager 路径在 `_d2h_stream` 上异步执行，由 `AsyncOutputSender` 凭 `_ev_d2h` 事件收口并在下步开头做 GPU 侧 `wait_event` 隔离。
5. **Eager Prefill 兼容路径（`role == hybrid`）**：
   - Prefill 步不占用常驻 Resident 池：步初一次性构建跨 24 层复用的历史行映射表 `(hist_host_rows, hist_dst_rows, hist_mask)`；每层通过单核 `laoyao_ops.hisparse_gather_plan` 零拷贝 UVA 拉入历史前缀行（PDL 直连 `dsa_fused_prologue`，消除逐层 CPU DMA 描述符拼装与双流事件切换）→ Prologue 写入本 chunk 新行并经 `_d2h_stream` 与本层 MLA/MoE 计算重叠异步回写 HostDRAM → 同步复制末 2 页至 GPU Active Tail 以无缝转入 Decode → 直接在 `ws_mla` 上调用 `sparse_mla_fwd`。

---

## `laoyaoOps` 算子边界与接口契约

HiSparse Decode + MTP + Full CUDA Graph 与 Hybrid Prefill 闭环直接接入 `laoyaoOps` 3 个 Blackwell SM100/SM103 离线 AOT 算子（TVM-FFI + PDL，零 `.item()`、零运行时 JIT、零片外 scratch、全量通过 `torch.cuda.set_sync_debug_mode("error")`）：

| 算子 | 职责与核心机制 | 关键输入 / 输出与约束 |
| --- | --- | --- |
| **`hisparse_resolve_residency`** | 1 CTA / 请求，跨 MTP 连续请求行在 Shared Memory 内联合去重；快路径直通 3 页环形 Active Tail；未命中走合并访存探测 `dgi` + warp-scan LRU 压紧 + 确定性淘汰分配（支持 PDL） | **In**：`logical_topk [T, K] i32`、`req_slots [T] i32`（`-1` 跳过）、`host_block_table`、`hot_block_table`、`tail_min_page`、`tail_gpu_blocks`、`valid_tokens [1] i32`、`host_num_rows`、`max_union_rows`；<br>**In/Out**：`device_global_indices [R, hot_size] i32`、`lru_slots [R, hot_size] i16`；<br>**Out**（支持预分配静态缓冲）：`out_physical_topk [T, K]`、`out_valid_counts [T]`、`out_miss_host_rows [T, K]`、`out_miss_gpu_rows [T, K]`、`out_miss_counts [T]`；<br>**约束**：`hot_size <= 32768`，动态 smem 覆盖 `q=8, K=2048, hot_size=18432`（< SM103 228 KiB）。 |
| **`hisparse_gather_compact`** | 1 Warp / 缺失行，固定 grid 读设备侧 `miss_counts[t]`，以 4 路流水线 128-bit `ld.global.cg.v4.u32` / `st.global.cg.v4.u32` 零拷贝 UVA 从 `cudaHostRegisterMapped` HostDRAM 搬运至 `gpu_mla_slab`；OOB 置零防脏读（支持 PDL） | **In**：`host_cache [H_rows, row_bytes] u8`（mapped pinned CPU）、`miss_host_rows [T, K]`、`miss_gpu_rows [T, K]`、`miss_counts [T]`、`block_size`、`gpu_block_stride_bytes`；<br>**Out**：原地写入 `gpu_cache [B, BS, row_bytes] u8`；<br>**约束**：纯字节搬运，`row_bytes % 16 == 0`（兼容 `576B / 656B / 1152B`），C++ 侧校验 `cudaPointerGetAttributes`。 |
| **`hisparse_gather_plan`** | 1 Warp / 计划行，最高 256 CTA × 32 warps 4 路流水线 128-bit `.cg` 零拷贝 UVA 将 Hybrid Prefill 历史前缀行按步级共享计划拉入单层临时 GPU 工作区 `ws_mla`（支持 PDL） | **In**：`host_cache [H_rows, row_bytes] u8`、`miss_mask [1, N_hist] u8`、`host_rows [1, N_hist] i32`、`dst_rows [1, N_hist] i32`、`block_size`、`gpu_block_stride_bytes`；<br>**Out**：原地写入 `staged_gpu_cache [B_ws, BS, row_bytes] u8`；<br>**约束**：步初构造一次计划跨 24 层零拷贝复用，零逐层 host 描述符分配。 |

---

返回 [Python GPU Worker 总览](gpu-worker.md) · [Prefill 上下文并行（PCP）](pcp.md) · [KDA 独立 TP 并行](kda-over-ep.md) · [DSpark 投机解码](dspark.md) · [CUDA Graph 设计](cuda-graph.md) · [GPU / 共享 DRAM 物理 KV 池](kv-pool.md) · [KV Cache 总体设计](../kv_manager/kv-cache.md) · [跨实例 KV 传输](../kv_transfer/kv-transfer.md)
