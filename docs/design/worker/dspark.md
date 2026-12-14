# Kimi K3.1 Pro DSpark 专有设计

> **这篇文档讲什么**：在通用 MTP 框架（[mtp.md](mtp.md)）之上，Kimi K3.1 Pro 配套的 **DSpark**（`Qwen3DSparkForCausalLM`，`K = 7`）在模型结构、Target 联动（Block AttnRes 隐态采集、KDA RecoverSSM 副流提交与边界导出、MLA+DSA 统一 Verify）及 Draft 流水线（SWA-2048 GQA + 7 步 Markov Head + 统一单图 Decode Full CUDA Graph）的专有实现。  
> **核心设计**：全路径直调 `laoyaoOps` SM103 AOT 算子（零回退）；Draft 5 层 Causal SWA KV 作为标准 `CacheGroupKind::SWA` 纳入 `KVPoolStore` 与 NIXL `KVTransfer`（原生支持 PD 分离）；Target KDA 状态提交放在副流与 Draft 零同步并行，并将 256 网格边界快照顺路折叠进同一次 `kda_recoverssm_commit` 核内。

## 模型结构与权重规格（`Kimi-K3.1-Pro-DSpark`）

DSpark 是 5 层 Causal SWA-2048 Qwen3 GQA 草稿模型（总权重 ~4.96 GB BF16，与 Target 共享 `embed_tokens` 与 `lm_head`）：

| 配置项 | 实测值 | 说明 |
| --- | --- | --- |
| `architectures` | `Qwen3DSparkForCausalLM` | 5 层 Qwen3 DecoderLayer，`hidden_size = 7168`，`intermediate_size = 14336`，`silu` |
| Attention 几何 | `H_q = 96`，`H_kv = 16`，`D = 64`，`sliding_window = 2048` | `TP = 8` 下 `local_H_q = 12`，`local_H_kv = 2`；`sliding_window_non_causal = false`（标准因果滑窗）；`q_norm`/`k_norm [64]`，`rope_theta = 10000`，`is_neox_style = True` |
| `aux_hidden_state_layer_ids` | `[76, 80, 84, 88, 92]`（**1-indexed**） | 对应 Target 0-indexed 第 `75, 79, 83, 87, 91` 层的 `partial_block` 输出；5 层拼接 `[T, 35840]` 经 `fc [7168, 35840]` + `hidden_norm [7168]` 投影为 Draft 隐态 |
| `block_size` / `mask_token_id` | `7` / `163839` | 每次生成 `K = 7` 个 draft token；`sample_from_anchor = true` |
| `markov_head` | `markov_rank = 512`，`draft_vocab_size = 163840` | `markov_w1` / `markov_w2` 均为 `[163840, 512]` BF16（TP 分片词表维或副本，视 `lm_head` 分片策略对齐） |
| `confidence_head` | `proj [1, 7680]` | 默认不启用动态截断，固定 `K = 7` 保持静态 `Q = 8` Full CUDA Graph 零重捕获 |

- **纯 Prefill 角色权重裁剪（`--role prefill`）**：PD 分离部署下，Prefill 实例只需写出 Prompt 对应的 Draft SWA Context-KV 供 Decode 节点拉取，不运行 Draft 推理与 Markov 采样——因此 `Qwen3DSparkModel` 仅加载 `fc`、`hidden_norm` 与 5 层 `k_proj` / `v_proj` / `k_norm`（约 ~0.7 GB），释放 `input_layernorm`/`post_attention_layernorm`/`q_proj`/`o_proj`/MLP/`norm`/`markov_head`/`confidence_head`（每卡省 ~4.2 GB HBM）且跳过 Draft CUDA Graph 捕获。

## Target 侧 Kimi K3.1 Pro 专有联动

### 1. 5 层 Aux Hidden State 零拷贝采集（`models/kimi_k3.py`）

- 启用 DSpark 时，`KimiK3Model.forward()` 在 0-indexed 层 `idx ∈ {75, 79, 83, 87, 91}` 结束时，直接将当前 `partial_block`（与 vLLM `VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=0` 一致）写入静态预分配缓冲 `aux_hidden[:, i * H : (i + 1) * H]`（`[T, 5 * 7168]`），兼容 Full CUDA Graph 固定地址。
- Prefill 阶段同样采集每个 chunk 的 5 层 `partial_block` 交给 `DSparkRunner.on_prefill_step()` 写入 Draft SWA Context-KV。

### 2. KDA RecoverSSM Verify + 副流异步 Commit 与 256 边界导出（`attention/kda_attn.py`）

- **`conv_state` 布局扩展**：启用 MTP 时，单槽 `conv_state` 长度从 `3` 扩为 `max_Q + 2`（`K = 7` 时 `max_Q = 8`，长度 `10`，每槽从 `795 KiB` 增至 `858 KiB`，约 +7.9%）；Prefill（`kda_causal_conv1d_prefill`）与 Commit（`kda_recoverssm_commit`）均将有效 3-tap 压紧在 `[0..2]`，所有快照与跨节点 PD 传输格式完全互通。
- **RecoverSSM 暂存缓冲**：每层 KDA 预分配 `correction_cache [max_reqs, H_local, max_Q, 128]`（FP32）与 `key_gate_cache [max_reqs, H_local, max_Q, 256]`（BF16），并一次性通过 `laoyao_ops.pack_kda_recoverssm_commit_table()` 打包为 CUDA-Graph-safe 的 `KdaRecoverSsmCommitTable`（零运行时 H2D）。
- **Target Verify 前向**：
  - Decode 统一走 `laoyao_ops.kda_recoverssm_verify(..., pending_accepted=None)`（原地滚动 `conv_state`、**不修改 `ssm_state`**，同时记录 `correction_cache` / `key_gate_cache`）。
  - **纯 Decode 首步本地前缀命中保护**：若请求首步存在只读 `restore_from > 0`（共享 PrefixCache 槽），在 Verify 前先经预打包 `KdaStateCopyTable` 调 `laoyao_ops.kda_state_copy(restore_from -> working_slot)`，保证 `kda_recoverssm_verify` 全程只操作独占 `working_slot`，绝不污染共享前缀槽。
- **副流异步 Commit ∥ Draft + 动态边界导出**：
  - 拒绝采样拿到 `commit_len` 后，GPU 上 3 行向量算术计算是否跨过控制面挂钩的 `kda_ckpt_pos`（如 `256`）：
    ```python
    crossed = (gpu_seq_len < ckpt_pos) & (ckpt_pos <= gpu_seq_len + commit_len) & (ckpt_slot > 0)
    boundary_recovery_lens = torch.where(crossed, ckpt_pos - gpu_seq_len, 0)
    boundary_state_indices = torch.where(crossed, ckpt_slot, 0)
    ```
  - 通过 CUDA Event 同步拒绝采样结果后，在独立 `kda_commit_stream` 上发射**单次** `laoyao_ops.kda_recoverssm_commit(..., table=commit_table, boundary_state_indices=..., boundary_recovery_lens=...)` 覆盖全部 69 层 KDA（~0.1–0.2 ms），与主流的 Draft 执行（~0.8–1.5 ms）完全重叠；下步 Verify 开始前由主流等待 `kda_commit_done` 事件。
  - 策略与 `latest_only` / `periodic` / `off` 及满池 best-effort 规则完全兼容，详见 [LinearState 前缀快照](../kv_manager/linear-state-snapshot.md)。

### 3. MLA + DSA 统一 `Q = 1 + K` Verify（`attention/mla_dsa_attn.py`）

- KV 写入：将 `[B * Q]` 的 latent K/V 与 Indexer K 经 `mla_kv_cache_insert` 按 GPU 计算的 `slot_mapping` 写入（超 `max_seq_len` 或无效槽位映射至 `0` 号 padding 槽）。
- 短上下文（`<= topk`）：直调 `laoyao_ops.dense_mla_fwd`（原生支持 `q_per_req = Q = 8` causal verify）。
- 长上下文（`> topk`）：`dsa_indexer_mqa_logits_paged(..., next_n=Q, causal_verify=True)` → `dsa_topk_select` → `sparse_mla_index_remap` → `sparse_mla_fwd` → `mla_value_gate`。
- 拒绝采样后多写到页内的未接受草稿 KV 无需擦除——下一步 Target Verify 从更新后的 `gpu_seq_len` 原地覆写，PrefixCache 仅发布 `<= confirmed_end` 的完整页。

## Draft 侧执行流水线与算子映射

### 1. `DraftSwaAttnBackend`（标准 `CacheGroupKind::SWA`）

- 布局：复现统一 `Layer-First` 字节池 `[num_layers=5, num_blocks + 1, page_bytes_per_layer]`，每层每页为 `[2, page_size, local_H_kv, D=64]`；精度由 `engine.draft_kv_cache_dtype` 控制（`auto` 默认 `bf16`，支持 `fp8_e4m3` 减半页字节与读带宽；`TP=1, H_kv=16, page_size=16` 下 5 层每页从 `320 KiB` 降至 `160 KiB`）。
- 算子：与 `attention/full_attn.py` 共用 `laoyaoOps` GQA 核（BF16 与 FP8 E4M3 均原生直调，零回退）：
  - **KV 写入**：`laoyao_ops.paged_kv_cache_insert`（融合 `K-RMSNorm + RoPE` 与可选 FP8 E4M3 量化单核直写统一 `[num_blocks, 2, page_size, H_kv, D]` 池）；
  - **滑窗注意力**：`laoyao_ops.paged_gqa_fwd(causal=True, sliding_window=2048)`（SM103 `tcgen05` + 4D TMA + 窗口感知 Split-KV，原生支持 BF16 与 FP8 E4M3 KV cache、均匀 `[B, Q, H_q, D]` 与变长 `cu_seqlens_q`）；
  - **Q/K Norm**：`laoyao_ops.rmsnorm`（`D = 64` 256-bit 静态特化，原生零拷贝 strided 3D `[T, H, 64]`）。
- **显存配额（`KVPoolStore`）**：混合池为 KDA 留定额槽位后，剩余 HBM 按每请求稳态比例分配给 MLA（Full）与 Draft SWA（每请求至多 33 页 ≈ 5.3 MiB，仅占总 HBM 极小比例，绝不挤压 MLA 容量）。

### 2. 单步 Decode 的 Draft 三阶段执行（主流 ∥ 副流 KDA Commit）

```mermaid
flowchart TD
    TV["Target Verify (Full CG, Q=8)\n产出 target_logits + aux_hidden [B, 8, 35840]"] --> REJ["拒绝采样 (output_rank) + 1 次 tp_broadcast\n产出 commit_len, accepted_tokens, bonus_token"]
    REJ -->|"Event -> 副流"| KDA["kda_commit_stream\n单次 kda_recoverssm_commit (69 层)\n顺路导出 256 boundary 快照"]
    REJ -->|"主流 Stage 1"| CTX["Draft Context-KV Prefill\n取已接受 [0..commit_len-1] 的 aux_hidden\nfc + hidden_norm -> 融合单 GEMM -> 单核写 5 层 SWA 池\n更新 gpu_seq_len += commit_len"]
    CTX -->|"主流 Stage 2 (Draft Full CG, B*7)"| FWD["5 层 Draft Forward\n1 个 anchor(bonus) + 6 个 mask_token_id=163839\npaged_gqa_fwd(causal=True, window=2048)\n写入 scratch 位置 [L', L'+7)"]
    FWD -->|"主流 Stage 3 (Draft Full CG)"| MKV["共享 lm_head -> base_logits [B, 7, V]\n7 步 dspark_markov_sample_step\n输出 draft_tokens [B, 7] + 可选 draft_logits"]
    KDA -.->|"下步 Verify 前同步"| NEXT["Step N+1 Target Verify"]
    MKV --> NEXT
```

- **Stage 1（Context-KV Prefill）**：对已验证 token 的 5 层 `aux_hidden` 执行 `fc + rmsnorm(hidden_norm)`，再以跨 5 层拼接权重做**单次融合 GEMM**产出 token-major `[T_ctx, L=5, 2, H_kv, 64]`，最后单核调用 `laoyao_ops.paged_kv_cache_insert(..., k_norm_weight=[5, 64], positions=..., cos_sin_cache=..., is_neox=True)` 一次性写完 5 层 SWA 页池 `[L, L + commit_len)`（无效/被拒后缀传 `slot_mapping = -1` 核内跳过），原地推进 `gpu_seq_len += commit_len`（新长度记为 `L'`）。
- **Stage 2（5 层 Draft Forward，固定 `B × 7`）**：输入由共享 Target `embed_tokens` 对 `[bonus_token, mask, ..., mask]`（`sample_from_anchor = true`：位置 0 为锚点 `bonus_token`，位置 `1..6` 为 `mask_token_id = 163839`，共 `K = 7` 个 query）查表得到，经 5 层 Qwen3 SWA-2048 层（`paged_kv_cache_insert` 融合 K-RMSNorm+RoPE 写 scratch 槽 `[L', L' + 7)` + `paged_gqa_fwd(causal=True, sliding_window=2048)`）及最终 `norm`，输出 `draft_hidden [B, 7, 7168]`。
  - 这些 scratch 槽由 C++ `SwaRequestKV` 的 `extra_query_tokens = 7` 预先备妥，**绝不越界、绝不发布进 PrefixCache**，并在下一步 Stage 1 被真实已验证 token 的 Context-KV 原地覆写。
- **Stage 3（Shared `lm_head` + 7 步 `dspark_markov_sample_step`）**：
  - 复用 Target 的 `lm_head` 一次算出 `base_logits [B, 7, V]`；
  - 循环 `step = 0..6`，将上一步采出的 token（`step = 0` 时为 `bonus_token`）送入 `laoyao_ops.dspark_markov_sample_step`（单核融合 `markov_w1` gather + `markov_w2` GEMM + `base_logits` 加和 + Murmur3 Gumbel/Greedy Split-V argmax）；
  - 非 Greedy 请求启用 `out_draft_logits` 原地 alias 复用预分配缓冲 `draft_logits [max_reqs, 7, V]`（`max_reqs = 16` 约 35 MiB，`max_reqs = 128` 约 280 MiB），供下一步 `dspark_rejection_sample(mode="logits")` 精确计算接受率，全面支持 Greedy + Temperature + Top-K + Top-P。
- **统一单图 Full CUDA Graph（`CudaGraphRunner`）**：
  - Full CUDA Graph 模式下不再拆分为独立的 `TargetGraph` + `DraftGraph`，而是由 `CudaGraphRunner` 按 `decode_capture_sizes` 降序捕获**每 bucket 单张统一图**，一并囊括 Stage 0（`prepare_graph_verify_batch` + 后端图内元数据派生）、Stage 1（Target 前向）、Stage 2（`compute_logits` + 统一核内按温度分流的 `dspark_rejection_sample(mode="logits")` + 原地更新 `gpu_seq_len`/`last_sampled_token`/`packed_out` + 图内分叉 `_kda_stream` / HiSparse `_d2h_stream`）及 Stage 3（Context-KV + 5 层 SWA + 共享 `lm_head` + 7 步 Markov + 写回 `draft_tokens`/`draft_logits` + 副流汇合）；
  - 彻底消除 Target 与 Draft 之间的全部 eager 微算子与 `aux_hidden` / `base_logits` 双份缓冲拷贝，同时单图原生覆盖纯 Greedy、随机采样与混合批量及 `Dummy` 锁步空槽。

### 3. PD 分离端到端流转

1. **Prefill 实例（`--role prefill`）**：Target Prefill 各 chunk 产出 5 层 `aux_hidden` → `DSparkModel.prefill_context_kv_only()` 顺路写入 Draft SWA 页池（超出 2048 窗口的旧页随 `SwaRequestKV::trim()` 自动裁剪，且完整页同步参与前缀缓存复用）→ `TransferManager::export_request()` 一次性导出 MLA + KDA + Draft SWA 窗口内存活槽位与首个 `handoff_token`。
2. **Decode 实例（`--role decode`）**：`TransferManager` 经 NIXL RDMA 并行拉取三组 KV（Draft SWA 仅 <= 5 MiB/请求/卡）→ 首步 Decode 以 `num_draft_tokens = 0` 进入统一 `Q = 8` Target Verify Full Graph（采出第 2 个 token 并写入新验证的 1 个 Context-KV）→ 立即跑 Draft 生成 7 个草稿 token → 从第 2 步 Decode 起全速进入 `K = 7` 投机加速。

返回 [MTP 与投机解码通用设计](mtp.md) · [Kimi K3.1 Pro 与 laoyaoOps 接入](kimi-k3.md) · [LinearState 前缀快照](../kv_manager/linear-state-snapshot.md)
