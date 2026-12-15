# KDA 独立 TP 并行（KDA-over-DP/EP 与全局状态池）设计

> **这篇文档讲什么**：支持通过 `parallel.kda_tp_size` 显式配置 KDA 线性注意力层的独立张量并行度（默认 `0` 自动取 `max(tp_size, ep_size)`，可显式指定 `1 / 2 / 4 / 6 / 8` 覆盖，如在 `DP=8, TP=1, EP=8` 下设 `kda_tp_size = 8` 全 EP 切分、`4` 拆两个 4 卡子组或 `1` 关闭跨 DP 切分），包含权重与通信收口、基于统一 `shard_size` 的**全局共享状态池**、全路径元数据全局化（Decode / Full CUDA Graph / MTP DSpark / Prefill-Hybrid）以及 L2 Host DRAM / NIXL 异构 P→D 协同设计。  
> **核心设计**：将 KDA 头切分并行度解耦为独立参数 `kda_tp_size`；当 `kda_tp_size == ep_size` 时零拷贝复用与 Shared Experts 共享的单份 MNNVL 3-stage `LamportCommBuffer`，当 `kda_tp_size != ep_size` 时为每个 KDA-TP 子组建立轻量通信组与缓冲；在 C++ `KVManager` 与 `KVPoolBuilder` 中用统一 `LocalPoolSpec.shard_size` 取代静态切分，使常规每 DP 池（`shard_size = tp_size`）与跨 DP 共享 KDA 池（`shard_size = kda_tp_size`）收敛为同一套模型，原生解锁跨 DP 零拷贝 HBM 前缀快照共享、L2 Host DRAM 卸载与任意同分片数 P→D NIXL 1-to-1 直传。

## 配置契约与典型收益（Kimi K3.1 Pro, `DP=8, TP=1, EP=8`）

### 1. `parallel.kda_tp_size` 配置与校验规则

在 `ParallelArgs`（[parallel_args.h](../../../csrc/config/groups/parallel_args.h)）新增 `std::size_t kda_tp_size = 0;`（环境变量 `LAOYAO_KDA_TP_SIZE`）：

- **解析规则**：
  - `kda_tp_size == 0`（默认）：自动解析为 `std::max(tp_size, ep_size)`（`ep_size > tp_size` 时免配自动跨 EP 切分；纯 `TP=8` P 节点或纯单 DP 时自然等于 `tp_size`）；
  - `kda_tp_size > 0`（显式设置）：严格使用指定值（如 `kda_tp_size = 1` 关闭跨 DP 切分、`kda_tp_size = 4` 拆 2 个 4 卡子组降低大 batch 聚合激活显存与通信量，或 `DP=4, TP=1, EP=1, kda_tp_size = 4` 在无 MoE EP 时独立启用）。
- **拓扑约束（`ParallelTopology` 与 `init_parallel_state` 构造期 Fail-Fast）**：
  1. `kda_tp_size >= tp_size` 且 `kda_tp_size % tp_size == 0`（每个 KDA-TP 组覆盖 `W_kda = kda_tp_size / tp_size` 个连续 DP 域，不拆裂单请求的 TP 组）；
  2. `(dp_size * tp_size) % kda_tp_size == 0`；
  3. 当 `kda_tp_size > tp_size` 时，单机 NVLink Lamport 要求 `kda_tp_size ∈ {2, 4, 6, 8}`；若同时 `ep_size > 1`，要求二者嵌套兼容（`ep_size % kda_tp_size == 0` 或 `kda_tp_size % ep_size == 0`）；
  4. `KdaAttention.__init__` 校验 `num_heads % kda_tp_size == 0`（K3.1-Pro `num_heads = 96`，整除 `1 / 2 / 4 / 6 / 8`）。

### 2. 收益对比（Kimi K3.1 Pro 69 层 KDA，`H=96, d=128, D=7168`）

每层可分片权重 `844.9 MiB` + 副本权重 `1.75 MiB`：

| 配置（`DP=8, TP=1, EP=8`） | `H_local` | 69 层 KDA 权重 / 卡 | 单卡省显存 | 状态池组织（单槽字节 / 卡） | 通信规模 |
| --- | --- | --- | --- | --- | --- |
| `kda_tp_size = 1`（关闭跨 DP） | `96` | `57.05 GiB` | `0` | 8 个孤立 DP 池（`428.6 MiB`） | 0 |
| `kda_tp_size = 4`（2×4 子组） | `24` | `14.35 GiB` | **`42.70 GiB`** | 2 个 4-DP 共享池（`107.2 MiB`） | 4 卡 Lamport AG/RS（聚合激活减半） |
| `kda_tp_size = 8`（默认全 EP） | `12` | `7.23 GiB` | **`49.82 GiB`** | **1 个 8-DP 全局池（`53.6 MiB`）** | 8 卡 Lamport AG/RS（复用 `ep_comm_buf`） |

- `kda_tp_size = 8` 叠加 Shared Experts EP（`-19.81 GiB`）单卡共释放 **`69.63 GiB`**，整机单卡权重从 `~255 GiB` 降至 `~185 GiB`，为 274 GiB 卡留出 `~85 GiB` KV/状态空间；中小 batch Decode 权重读带宽降 8×，GEMM 从 memory-bound 聚合至 Tensor Core 甜蜜区，并消除跨 DP 负载偏斜。

## 权重切分与通信组复用

```mermaid
flowchart LR
    X["hidden_states [t_dp, H]"] --> SL["TP 切片 + pad 至 t_ep<br/>ep_token_slice"]
    SL --> AG["ps.kda_all_gather<br/>MNNVL Lamport AG -> [kda_tp*t_ep, H]"]
    AG --> IN["in_proj (1/kda_tp_size 头)<br/>[q|k|v|g|f_a(rep)|b]"]
    IN --> CORE["KdaBackend.forward<br/>(Layer 0 一次性全局元数据 -> 69 层复用)"]
    CORE --> OP["o_proj (reduce_results=False)"]
    OP --> RS["ps.kda_reduce_scatter<br/>MNNVL Lamport RS -> [t_ep, H]"]
    RS --> TP["若 tp>1: tp_all_gather[:t_dp]<br/>否则: [:t_dp]"]
```

- **线性层与参数泛化（零权重加载器改动）**：
  - `layers/linear.py`：`ColumnParallelLinear` 补齐可选 `(shard_rank, shard_size)`，与 `MergedColumnParallelLinear`、`RowParallelLinear` 对齐；
  - `attention/kda_attn.py`：`KdaAttention` 将 `(tp_rank, tp_size)` 泛化为 `(shard_rank, shard_size) = (ps.kda_tp_rank, ps.kda_tp_size)`；令 `self.cross_dp = ps.kda_tp_size > ps.tp_size`，`o_proj(reduce_results=not self.cross_dp)`，`in_proj / f_b_proj / o_proj / conv_weight / a_log / dt_bias` 自动按 `kda_tp_size` 切分，`KimiLinearForCausalLM._load_kda_weight` 零修改。
- **`ParallelState` 通信组与原语收敛（`distributed/parallel_state.py`）**：
  - **零冗余建组与缓冲复用**：
    - `kda_tp_size == tp_size`：直接复用 `tp_group`，无跨 DP 通信与额外缓冲；
    - `kda_tp_size == ep_size`（最常见旗舰配置）：`kda_tp_group` 直接指向 `ep_group`，`kda_comm_channel` 直接指向 `ep_comm_channel`（**零额外建组、零额外对称显存**）；
    - `kda_tp_size > tp_size` 且 `kda_tp_size != ep_size`（如 `EP=8, kda_tp=4` 或 `EP=1, kda_tp=4`）：按 `(pp, cp)` 内 `(stage_idx // kda_tp_size) * kda_tp_size + [0..kda_tp_size-1]` 构建 `kda_tp_group` 并绑定独立隔离通道 `LamportCommChannel`（64 MiB 3-stage `data` + 32 MiB 2-stage MC `gemm_rs` + 64 KiB `meta`）。
  - **共享原语**：
    1. 将 `LatentMoE._prepare_ep_token_slice` 抽为公共辅助，供 `LatentMoE` 与 `KdaAttention` 共享 `TP 切片 → pad 至 t_ep → 尾端 tp_all_gather[:t_dp]`；
    2. 统一底层 Lamport 辅助并暴露 `kda_all_gather` / `kda_reduce_scatter` / `kda_linear_reduce_scatter`（`M >= 512` 走专用 2-stage MC `gemm_reduce_scatter`，免 Direct↔MC 模式切换 barrier）与 `kda_all_gather_int32`：对非负 `int32` 元数据直走专用 64 KiB `meta` 缓冲（避免 1-CTA 清零大激活缓冲，零 NCCL、Full CUDA Graph 安全）。

## 统一 `shard_size` 全局共享状态池

当 `kda_tp_size > tp_size` 时，每条请求的 KDA 状态均匀分布在所属 KDA-TP 组的 `kda_tp_size` 张卡上（覆盖 `W_kda = kda_tp_size / tp_size` 个连续 DP 域），物理上不再属于单个 DP rank。在控制面中用**统一分片度 `shard_size`** 将常规每 DP 池与跨 DP 共享池收敛为同一个数学模型（无任何 KDA 或 EP 特化分支）：

令 stage 内扁平下标 `stage_idx = dp_rank * tp_size + tp_rank`，池声明 `shard_size`（`0` 视为 `tp_size`）：
- **池归属组**：`group_id = stage_idx / shard_size`，覆盖连续 DP 域 `[group_id * W, (group_id + 1) * W)`，其中 `W = shard_size / tp_size`；
- **片内序号**：`shard_rank = stage_idx % shard_size`；
- **常规每 DP 池**（`shard_size = tp_size`）：`group_id = dp_rank`、`W = 1`、`shard_rank = tp_rank`；
- **KDA-TP 共享池**（`shard_size = kda_tp_size`）：`W = kda_tp_size / tp_size`，同组 `kda_tp_size` 张卡合并为 **1 个全局 HBM 池**（`DP=8, TP=1, kda_tp=8` → 1 个全局池覆盖 `[0, 8)`；`kda_tp=4` → 2 个共享池分别覆盖 `[0, 4)` 与 `[4, 8)`）。

### 控制面与 Worker 侧极简协同

1. **握手协议（1 字段）**：`LocalPoolSpec` 新增 `std::size_t shard_size = 0`（0 默认 `tp_size`）；`AttentionBackend` 新增 `kv_shard_size() -> int`（默认 `ps.tp_size`，`KdaBackend` 返回 `self.shard_size = ps.kda_tp_size`）。
2. **`PoolMeta` 连续域区间**：`csrc/kv_manager/types/physical_page.h` 的 `PoolMeta` 在 `domain_id` 旁增加 `std::size_t domain_count = 1`（常规池 `[dp, dp + 1)`，共享池 `[group_dp_base, group_dp_base + W)`）。
3. **`KVPoolBuilder::build()` 统一合并**：
   - 全部 `DeviceHBM` 本地池按同一公式 `(stage_idx / shard_size, pp, cp, global_group_sig)` 合并为 `global_pool_id`，容量取组内 `shard_size` 张卡的 `min(available_blocks)`，校验组内 `bytes_per_block` 一致并将全组 rank 写入 `PoolBindingTable`；
   - 跨 PP/CP HBM 块数对齐使用 `meta.covers_domain(dp)` 替代 `meta.domain_id == dp`。
4. **调度路由与监控联动**：
   - `DomainPlacement` 与 `InstanceMonitor` 遍历 `[meta.domain_id, meta.domain_id + meta.domain_count)`，使每个 DP 域 `dp` 的 `hbm_pools(dp)` 自动包含 `[P_kda_group, P_mla_dp]`；
   - `PoolReserver::resolve_target_pools()` 仍通过 `pools_of(g) ∩ target_pools(dp)` 为每组精准选出唯一 HBM 池。
5. **Worker 物理池与状态表零特化**：
   - `PhysicalKVPool` 保持标准 `[L, num_blocks + 1, _local_slot_bytes]`（`_local_slot_bytes` 为单卡 `H_local` 槽大小），**无需窗口偏移或特殊布局**；`KVManager` 分配的 `PageId p` 直接是全组统一的物理槽 `p + 1`，`LinearStateTableMixin` 与 `KvDeltaPlanner` 零改动；
   - **显存配额（`KVPoolStore.build_worker_spec`）**：该池服务组内 `W_kda * max_reqs`（`scheduler.max_batch_size` 为单 DP 上限）并发请求，自动配额保底 `W_kda * max_reqs + 1`（关快照时 `W_kda * max_reqs`）；显式 `--linear-state-slots N` 语义直观即该共享池总槽数 `N`；
   - **跨 DP 前缀共享与并发 COW 安全**：组内任一 DP 域导出的 KDA 前缀快照挂在共享池 `P_kda_group`，同组其他 DP 域的新请求直接在 HBM 零拷贝命中复用；即使不同 DP 域的两条请求同一步并发命中同一快照槽 `S`，KDA 原生双槽 COW 分配只读共享 `restore_from = S` 与互不重叠的独占 `working_slot = W1 / W2`，`kda_fused_decode`、`kda_chunk_prefill` 与 `kda_state_copy` 均原生安全；
   - **MTP RecoverSSM 暂存缓冲**：`correction_caches` 与 `key_gate_caches` 形状为 `[W_kda * max_reqs, H_local, max_Q, 128/256]`（总显存不变，`profile_workspace_bytes` 同步乘 `W_kda`）。

## L2 Host DRAM 与 NIXL 异构 P→D 原生打通

统一 `shard_size` 模型使本地分层卸载与跨实例传输无需特化分支即可天然兼容任意 `kda_tp_size`：

- **L2 共享 Host DRAM 卸载（[kv-transfer-planner.md](../engine/kv-transfer-planner.md)）**：
  - `KvTransferPlanner::plan_step()` 本身按 `bindings_.find_local_pool(rank, pool_id)` 扇出给绑定该全局池的全部 `shard_size` 张卡，自动同步下发 Demote/Promote 并由 `StepResultCollector` 等齐全组回执；
  - `KVPoolBuilder` 的 HostDRAM `SharedRegionKey` 统一为 `(global_pool_id, pp, cp, tp_shared ? 0 : stage_idx % shard_size)`（同一分片号跨组共享 `memfd`），`KVPoolStore.build_worker_spec` 单块整机 DRAM 预算统一按 `(tp_shared ? 1 : shard_size) * pp_size * cp_size` 折算；
  - `ModelRunner` 中活跃 Eager 步逐层 H2D 重叠、Full CG 与 `Dummy` 步进前向前 `_wait_h2d_done()`，全组零竞态。
- **NIXL 跨实例异构 P→D 直传（[kv-transfer.md](../kv_transfer/kv-transfer.md)）**：
  - `PoolRegionInfo` 泛化为携带 `(shard_rank = stage_idx % shard_size, shard_size)`，`TransferPlanner` 以 `(pp, cp, shard_rank)` 对齐分片并校验 `src.shard_size == dst.shard_size`（`tp_shared` 池仍支持任意异构 TP）；
  - 于是 `P(TP=8) → D(DP=8, TP=1, kda_tp=8)`（8 路 12-Head）、`P(TP=4) → D(DP=8, TP=1, kda_tp=4)`（4 路 24-Head）、`P(TP=1) → D(DP=8, TP=1, kda_tp=1)`（单路 96-Head）均 1-to-1 并行 RDMA Pull 直通，不匹配分片数时清晰 Fail-Fast。

## 控制面步态锁步与四路径元数据全局化

`ParallelTopology::lockstep_group_size()` 泛化为 `std::max(ep_size, resolved_kda_tp_size() > tp_size ? resolved_kda_tp_size() : 1)`，统一驱动 `StepPlanPipeline`（空闲 DP 域转 `Dummy`）、`CudaGraphPlanner`（跨组锁步选 bucket）与 `EpMetaPlanner`（在 [execution-plan.md](../engine/execution-plan.md) 的 `EpStepMeta` 中下发 `padded_tokens` 与新增 1 字节 `bool is_decode`；当 `is_decode == true` 时，`Dummy` 占位 token 取 `decode_tokens_per_req_` 保证 `t_ep * tp_size >= Q`），使同组所有 rank 零 GPU 同步走入一致分支：

### 1. 纯 Decode（`ep_meta.is_decode == True, max_decode_q == 1`，Eager & Full CUDA Graph）

- 每个 token 即独立请求，各 rank 取本卡 TP 切片 `[lo:hi]` 的 `(in_slot, out_slot, has_init, 0)`（已为全局物理槽，Dummy/padding 行填 0）组成 16B 对齐 `[t_ep, 4]` `int32` 张量。
- **Layer 0 一次性同步**：执行 1 次 `kda_all_gather_int32` 得 `[kda_tp_size * t_ep, 4]` 并缓存到本步 `KdaMetadata`，其余 68 层零通信复用，直调 `laoyao_ops.kda_fused_decode`（槽 0 核内跳过状态读写并输 0）。
- **Full CUDA Graph**：`prepare_metadata_for_replay()` 仅原地更新本地静态 `_cg_local_meta[:t_ep]`（零跨卡调用、零 host sync）；Layer 0 元数据 AG 与全 69 层计算全部捕获进单张 CUDA Graph。

### 2. MTP / DSpark Verify（`ep_meta.is_decode == True, max_decode_q > 1`，Eager & Full CUDA Graph）

- 全局统一请求宽 `bs_ep = (t_ep * ps.tp_size) // Q`（`TP=1` 时 `bs_ep = t_ep // Q`；Full CG 时 `bs_ep = padded_bs`）。
- 各 rank 将本域请求打包为 16B 对齐 `[bs_ep, 4]` `int32`：`(working_slot, restore_from, chunk_len_w, 0)`（`bs_w == 0` 的 Dummy 域 `chunk_len_w = t_ep`、槽全 0）。
- **Layer 0 一次性同步 + 全局 COW**：
  1. 执行 1 次 `kda_all_gather_int32` → 按 `view(W_kda, tp_size, bs_ep, 4)[:, 0]` 取出每个 DP 域唯一规范元数据 `[W_kda * bs_ep, 4]`；
  2. 对 `global_restore -> global_working` 执行 1 次全 69 层 `laoyao_ops.kda_state_copy`（核内跳过 `<= 0` 或 `src == dst`，无 COW 时 ~2 µs 空过，Full CG 零主机分支），本地 `restore_from` 在 `prepare_metadata` / `prepare_metadata_for_replay` 拷入后立即清零。
- **69 层 Verify 算子调用**：
  - **`TP = 1`**：`gathered_x` 按 `[(W_kda * bs_ep) * Q, H]` 严格连续，**零 `token_indx`、零拷贝**直调 `kda_recoverssm_verify(..., query_start_loc=None, token_indx=None)`；
  - **`TP > 1`**：利用 `laoyao_ops.kda_recoverssm_verify` 原生 `token_indx` 零拷贝 gather/scatter 拼接跨 TP 切片的同一请求 token（Full CG 下 `chunk_len_w == t_ep` 静态常量映射；Eager 下按 `chunk_len_w` 向量化计算有效行，padded 请求 `query_start_loc` 长度置 0 且 `out` 零初始化，杜绝跨行写碰撞）。

### 3. MTP / DSpark 副流异步 Commit（`_kda_stream` ∥ 主流 Draft）

- 拒绝采样后，在 `DSparkRunner` 的 `_kda_stream` 上各 rank 将本步提交参数打包为 16B 对齐 `[bs_ep, 4]` `int32`：`(working_slot, commit_len, bnd_slot, bnd_len)`（`bs_ep` 复用本步 Verify 缓存的 `_last_verify_bs_ep`）。
- 执行 1 次 `kda_all_gather_int32` → 取 `[:, 0]` 得 `[W_kda * bs_ep, 4]` → 单次 `laoyao_ops.kda_recoverssm_commit` 覆盖全部 69 层与全部 `W_kda` 个 DP 域（顺路完成 256 网格边界快照导出，槽 0 自动跳过）。
- **Dummy rank 锁步**：`ModelRunner.execute_plan()` 中，当 `plan.kind == DUMMY`、`speculator is not None` 且 `ep_meta.is_decode == True` 时，同样在 `_kda_stream` 发起空载荷 `commit_verify_dummy()` 并挂起 `_kda_pending = True`。Draft 为纯本地 DP/TP 计算不碰 `kda_comm_buf`，且下步前向开始前由 `sync_before_target_step()` 等齐 `_ev_kda_done`，全程零竞争、零死锁且保持 Commit 与 Draft 异步重叠。

### 4. Prefill / Hybrid（`ep_meta.is_decode == False`，Eager）

- 每步在 `prepare_metadata()`（Layer 0 前）汇总本 KDA-TP 组内各 DP 域序列长度（`StepBatch.q_lens_cpu` 已在 CPU，零额外 GPU 同步）并经 1 次 `kda_all_gather_int32` 汇总 `[max_B, 8]` 的 `(in_slot, out_slot, has_init, ckpt_off, ckpt_slot)`，构造全局连续 `cu_seqlens_q` 与有效 token 索引 `valid_rows`（长度 `T_valid = sum_w t_dp(w)`）。
- 每层 `kda_all_gather(x_pad)` 后：
  - 若 `tp_size == 1` 且组内无 padding（`T_valid == kda_tp_size * t_ep`）：**零拷贝**直接跑 `in_proj → kda_causal_conv1d_prefill → kda_chunk_prefill → o_norm → o_proj`；
  - 若存在 Dummy / 不对称 padding 或 `tp_size > 1`：先 `index_select(0, valid_rows)` 压紧为 `[T_valid, H]` 再跑投影与 Prefill 核（消除非对称 Prefill 的无效计算与激活显存），算完 `o_proj` 后 `index_copy_` 回 `[kda_tp_size * t_ep, H]` 执行 `kda_reduce_scatter`。

## Fail-Fast 边界（零静默回退）

- `kda_tp_size` 违反整除/嵌套/Lamport 支持集合（`{2, 4, 6, 8}`）或 `num_heads % kda_tp_size != 0` 时启动期直接报错；
- `kda_comm_buf` 未绑定或 `ep_meta` 缺失时一律 Fail-Fast，绝不静默降级至 NCCL 或复制权重；
- `KVPoolBuilder` 中同分片组内 `bytes_per_block` / 组签名不一致，或 `TransferPlanner` 中源/目标非 `tp_shared` 池 `shard_size` 不相等时直接报错。

返回 [Kimi K3.1 Pro 与 laoyaoOps 接入](kimi-k3.md) · [Python GPU Worker 总览](gpu-worker.md) · [GPU / 共享 DRAM 物理池](kv-pool.md) · [跨实例 KV 传输](../kv_transfer/kv-transfer.md) · [DSpark 专有设计](dspark.md)
