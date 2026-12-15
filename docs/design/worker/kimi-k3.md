# Kimi K3.1 Pro 与 laoyaoOps 接入设计

> **这篇文档讲什么**：Python GPU Worker 接入独立算子库 `laoyaoOps`（Blackwell SM103 AOT `.so` + TVM-FFI）及 Kimi K3.1 Pro（`KimiLinearForCausalLM` / `KimiK31ForConditionalGeneration` 纯语言骨干）的模块划分、物理池布局与并行融合设计。  
> **核心原则**：已由 `laoyaoOps` 覆盖的算子一律直调 AOT 核、Fail-Fast 零静默回退；所有新能力按高内聚模块平级拆分（`layers/`、`attention/`、`models/`），不向既有文件堆砌。

## 模块划分与算子映射

```text
python/laoyao_infer/
├── layers/
│   ├── activation.py     # SiLUAndMul / SiTUAndMul -> laoyao_ops.{silu,situ}_and_mul
│   ├── norm.py           # RMSNorm / LayerNormFP32 / FusedRMSNormGated / AttnResidual -> laoyao_ops
│   ├── sampler.py        # GreedySampler -> laoyao_ops.argmax_sample
│   ├── linear.py         # 全量直调 skinny_bf16_gemm（支持融合 residual），含 ReplicatedLinear 与支持混合分片/对齐填充的 MergedColumnParallelLinear
│   └── latent_moe.py     # LatentMoE（Latent Down/Up + MXFP4 路由专家 + Shared Experts 跨 EP 分片与双流重叠）
├── attention/
│   ├── base.py           # + LinearStateTableMixin 与 AttentionBackend.release_pool()
│   ├── kda_attn.py       # KdaAttention + KdaBackend（CacheGroupKind.LINEAR_STATE）
│   └── mla_dsa_attn.py   # 权重吸收 MlaDsaAttention + MlaDsaBackend（SM103 AOT DSA/Sparse/Dense MLA, tp_shared_kv=True）
└── models/
    ├── kimi_k3.py        # KimiLinearForCausalLM / KimiK31ForConditionalGeneration（语言骨干）
    └── registry.py       # 提取多模态 text_config 并注册 Kimi K3 架构
```

| 架构组件 | 对应模块 | `laoyaoOps` 算子 | 说明 |
| --- | --- | --- | --- |
| Dense BF16 线性层 | `layers/linear.py` | `skinny_bf16_gemm` | `M <= 64` 走 SM103 低延迟 AOT 核，`M > 64` 走 cuBLASLt；`LatentMoE` 融合 `shared_experts.down_proj + routed_up` residual |
| RMSNorm / LayerNorm / Gated RMSNorm | `layers/norm.py` | `rmsnorm` / `layernorm_fp32` / `fused_rmsnorm_gated` | 全量直调 SM103 AOT，零回退 |
| Block AttnRes（`block_size=12`） | `layers/norm.py` + `models/kimi_k3.py` | `attn_residual` + `rmsnorm`（Layer 0 Pre-Attn） | 权重加载期离线折叠 `cw = bf16(res_norm * res_proj)`；Output AttnRes 与 Final `model.norm` 融合为单次 `attn_residual` |
| Dense SiTU / SwiGLU 激活 | `layers/activation.py` | `situ_and_mul` / `silu_and_mul` | Layer 0 Dense MLP 与 Shared Experts 均走 `situ_and_mul(beta=4.0, linear_beta=25.0)` |
| Latent MXFP4 MoE（896E Top-16） | `layers/latent_moe.py` | `rmsnorm`、`moe_router_gemm`、`moe_topk_routing`、`mxfp4_moe_{prefill,decode}`、`mxfp4_mega_moe` | 预量化 checkpoint 直接重排 UE8M0 为 `SWIZZLE_32_4_4`（零反量化）；`ep=1` 走 TP 域分片（`mxfp4_moe_{prefill,decode}`），`ep>1` 走单机 NVLink/NVSwitch 融合 `mxfp4_mega_moe`（全 92 层共享单份 `MegaMoESymmBuffer`） |
| KDA 线性注意力（69 层） | `attention/kda_attn.py` | `kda_causal_conv1d_prefill`、`kda_chunk_prefill`、`kda_fused_decode`、`fused_rmsnorm_gated` | `in_proj` 合并 `q/k/v/g/f_a/b` 为单次 GEMM（16 对齐零拷贝视图）；Prefill/Decode/Verify 全路径片上融合 `f_b_proj`；原生双槽零拷贝 COW |
| MLA + DSA 稀疏注意力（24 层） | `attention/mla_dsa_attn.py` | `dsa_fused_prologue`、`fused_q_kv_rmsnorm`、`mla_kv_cache_insert`、`mla_q_concat_quant`、`dsa_indexer_q_quant_fold`、`dsa_indexer_k_gather`、`dsa_fused_mqa_topk_prefill`、`dsa_indexer_mqa_logits_{prefill,paged}`、`dsa_topk_select`、`sparse_mla_index_remap`、`dense_mla_fwd`、`sparse_mla_fwd`、`mla_value_gate` | `in_proj` 合并 `[q_a\|kv_a\|g_proj\|wk\|weights_proj]`（16 对齐混合分片）、`q_proj` 合并 `[q_b\|wq_b]`；权重吸收（`W_UK`/`W_UV^T`）；全路径零拷贝单次输入 GEMM，无需副流与阈值分支 |
| Greedy 采样 | `layers/sampler.py` | `argmax_sample` | 替代 `torch.argmax` |

## 物理 KV/状态池布局与混合显存预算

两种新后端完全复用统一的 `Layer-First` 连续字节池 `[num_layers, num_blocks + 1, page_bytes_per_layer]`（0 号槽为 padding sink，C++ `PageId p -> p + 1`），确保 HBM ↔ HostDRAM `KVTransfer` 按页单次原子搬运：

1. **`KdaBackend`（`CacheGroupKind.LINEAR_STATE`，`checkpoint_interval = 16`）**：
   - 每层每槽连续打包 `[ssm_state | conv_state]`（`ssm_state` 精度由 `engine.linear_state_dtype` 控制，`auto` 默认 `fp32`，支持 `bf16` 减半显存与读带宽并触发 Blackwell `tcgen05` BF16 Verify 核）：
     - `ssm_state`：`[H_local, 128, 128]` FP32（`H_local × 65536 B`）或 BF16（`H_local × 32768 B`）
     - `conv_state`：`[3, 3 × H_local × 128]` BF16（`SD` 布局，`H_local × 2304 B`；启用 MTP 时扩展为 `max_Q + 2`）
   - `page_bytes_per_layer = H_local × (67840 B [FP32] | 35072 B [BF16])`（256B 对齐且元素跨度严格被 16 整除），`ssm_state[l]` 与 `conv_state[l]` 均为**零拷贝 strided 视图**。
   - **原生双槽 COW**：`LinearStateTableMixin` 维护 1D GPU `working_slot` / `restore_from` 表；首步命中快照时直接以 `in_state_indices = restore_from`、`out_state_indices = working_slot`、`has_initial_state = True` 传入 KDA 核，**无需额外拷贝核**；新请求 `start_pos == 0` 且无快照时 `has_initial_state = False`；`Dummy` 步槽 0 自动跳过写入。
2. **`MlaDsaBackend`（`CacheGroupKind.FULL`，`tp_shared_kv() = True`）**：
   - 每层每页按 16B 对齐连续打包 `[mla_page | idx_page]`，由 `engine.kv_cache_dtype`（`auto`/`bf16`/`fp8_e4m3`/`fp8_ds_mla`）与 `engine.indexer_kv_dtype`（`auto`/`fp8_e4m3`/`mxfp4`）控制，通过 `torch.as_strided`（`stride(0) = page_bytes_per_layer`）直接暴露零拷贝 3D 视图 `mla_caches[l]` 与 `idx_caches[l]` 供 SM103 AOT 核按 `block_stride_bytes` 寻址，**无需修改 C++ `KVManager`/`KVTransfer`**：
     - `mla_page`：`[page_size, 576]` BF16（`1152 B/tok`）、`FP8_E4M3`（`576 B/tok`）或 `FP8_DS_MLA`（`656 B/tok`）
     - `idx_page`：block-planar 量化 Indexer K，`FP8_E4M3`（`132 B/tok`）或 `MXFP4`（`68 B/tok`，无 DSA 时 0 字节）
   - 跨 TP 共享完全一致的 KV 字节（HostDRAM `tp_shared = True` 不重复占内存），NIXL 跨实例按页搬运一次带走 MLA + Indexer 两段数据。
3. **混合组显存预算（`KVPoolStore.build_worker_spec`）**：
   - 真实 Kimi K3.1 Pro（TP=8）中，KDA 单槽占 `53.6 MiB`（每请求仅需 1 个工作槽 + 少量前缀快照），而 MLA+DSA 单页仅 `0.47 MiB`（BF16+FP8，若切 FP8+MXFP4 更降至 `0.24 MiB`，随上下文线性增长）。
   - 同时存在 `LINEAR_STATE` 与页式组（`FULL`/`SWA`）时，先按 `max_reqs`（预留前缀快照余量）给 `LINEAR_STATE` 组分配槽数，再将剩余 HBM 全量分给页式组，避免线性状态槽位饿死 MLA 页池；单组模型保持原有公式不变。

## Latent MXFP4 MoE 并行与通信融合

- **8× L20D（274 GiB/卡）部署显存账**：1.45 TB 权重中 ~1.44 TB 为 92 层 × 896 专家 MXFP4 权重、~22.6 GiB 为 92 层 BF16 Shared Experts。无论纯 TP（`dp=1, tp=8, ep=1`）、旗舰 DP+EP（`dp=8, tp=1, ep=8`）还是混合 DP+TP+EP（`dp=4, tp=2, ep=8`），每卡均仅载入 112 个路由专家（~180 GiB）+ `1/8` 共享专家（~2.8 GiB，较跨 DP 副本立省 **~19.8 GiB/卡**）+ 其余稠密权重 ≈ `190 GiB`/卡，留出 ~`80 GiB` HBM 给 KV/激活；加载流按 `[expert_offset, expert_offset + num_local_experts)` 与 `ep_rank / ep_size` 流式切片，零冗余显存峰值。
- **两种专家并行路径**：
  1. **`ep_size == 1`（TP 域专家分片，`SWIZZLE_32_4_4` 权重）**：各卡算本卡专家 `mxfp4_moe_{prefill,decode}` → `tp_all_reduce` 回紧凑 latent 维 → `routed_expert_norm` + `routed_expert_up_proj`，仅 `tp_rank == 0` 将 `routed_up` 作为 `residual` 融合进 `shared_experts.down_proj(reduce_results=False)`，末尾共享**单次 `tp_all_reduce`**。
  2. **`ep_size > 1`（DP+EP / TP+EP 融合 `mxfp4_mega_moe`，8 行交错 `[gate:8, up:8]` + UTCCP MN-major `int32` SF 权重）**：`ParallelState` 按 `(pp, cp)` 阶段内 `(dp, tp)` 展开构建 `ep_group`（要求 `ep_size | dp_size * tp_size` 且 `tp_size | ep_size`，单机 NVLink `ep_size <= 8`）；`ModelRunner` 在 `probe_worker_spec()` 前按 rank 集合去重为全部 92 层 MoE 绑定**单份共享双缓冲 `MegaMoESymmBuffer`** 与**隔离式 `LamportCommChannel`**（64 MiB/stage 3-stage `data` 激活缓冲 + 32 MiB/stage 2-stage MC 专用 `gemm_rs` 缓冲 + 跨 DP 64 KiB/stage `meta` 元数据缓冲，均计入精确显存预算），并通过 `ForwardContext.fork_join()` 复用单条 `_aux_stream`（含 2 个复用 `cudaEvent`，`close()` 同步释放）；C++ `EpMetaPlanner`（`PlannerPhase::ExecutionMeta`）在规划期为全 EP 组下发严格一致的 `EpStepMeta::padded_tokens`（零运行期 GPU 同步，`Dummy` 域全行置 `is_padding=True`）。
- **Shared Experts 跨 EP 自动分片与双流无死锁重叠（`ep_size > tp_size` 自动启用）**：
  - **统一静态权重排布（Prefill / Decode 共用）**：`MergedColumnParallelLinear` / `RowParallelLinear` / `DenseMLP` 支持可选 `(shard_rank, shard_size)`，`LatentMoE` 在 `ep_size > tp_size` 时按 `(ep_rank, ep_size)` 切分共享专家（每卡仅存 `gate_up_proj [2 * I_local, H]` 与 `down_proj [H, I_local]`，`I_local = I_shared / ep_size`）；`ep_size == tp_size`（如纯 TP=8）保持既有 TP 分片 + 单次 `tp_all_reduce`。
  - **按精确通信交叉点 `2 * t_ep > 3 * I_local` 在全 EP 组确定性切分两条路径**（因 `t_ep = ep_meta.padded_tokens` 跨 EP 组严格一致，零分支死锁风险；任意时刻全机仅 1 条流执行多卡通信，Eager 与 Full CUDA Graph 均安全）：
    1. **Decode / 小 chunk Prefill（`2 * t_ep <= 3 * I_local` → Token-AG + 3-Stage Overlap + RS / Fused GEMM-RS）**：Stage 1 `[router + topk + routed_down ∥ ep_all_gather(x_pad)]` → 当聚合行数 `M >= 128` 满足融合条件时：Stage 2 `[mxfp4_mega_moe ∥ shared gate_up + act]`（零 `[W*t_ep, H]` 中间物化）→ Stage 3 `[CTA 限流(112) 融合 ep_linear_reduce_scatter(down_proj) ∥ routed_norm + routed_up]` → 原地 `add_`；小批 `M < 128` 时回退 Stage 2 `shared(gathered_x)` + Stage 3 `ep_reduce_scatter`；交叉点保证聚合 token 数天然封顶在 `ep * t_ep <= 1.5 * I_shared`，超长步的 `mxfp4_mega_moe` 按 `symm_buf.max_num_tokens` 锁步分块。
    2. **Hybrid 大 chunk Prefill（`2 * t_ep > 3 * I_local` → Weight-AG + 2-Stage Overlap，零 RS）**：Stage 1 `[router + topk + routed_down ∥ 24-CTA 限流 ep_all_gather(W_gu, W_down.T)]` → Stage 2 `[mxfp4_mega_moe ∥ 仅对本卡真实 chunk_len 行执行本地 Shared MLP]`（利用 `view(T * ep, 2 * I_local)` 零转置配对 `gate_r/up_r`，`Dummy` 域仅算 1 行零浪费）→ Stage 3 `[routed_norm + routed_up(residual=shared_out)]`（残差直接融合进 `routed_up`，零 ReduceScatter）。
  - **混合 `tp_size > 1`（如 `DP=4, TP=2, EP=8`）顺带减算**：在 `router / routed_down / routed_norm / routed_up` 前即按 TP 切分本卡 `chunk_len` 行，三阶段合并后再执行唯一 1 次 `tp_all_gather`，同步省去 `tp_size` 倍稠密投影算力；EP 通信原语统一收口在 `ParallelState.{ep_all_gather, ep_reduce_scatter, ep_linear_reduce_scatter}`，直调 `laoyaoOps` SM103 AOT **MNNVL Lamport AG/RS 与专用 2-stage MC `gemm_reduce_scatter`**（全路径零 NCCL 与零静默回退）。
- **权重兼容**：同时支持加载真实 checkpoint 的 `language_model.` 前缀、`A_log` 末尾 0 填充裁剪（`[128] -> [96]`）、`kv_b_proj` 加载期直接切片为权重吸收态 `W_UK [H_local, 128, 512]` 与 `W_UV^T [H_local, 128, 512]`（零额外 HBM）、预量化 `w{1,2,3}.weight_packed` + `weight_scale`（EP 原地打包 8 行交错 + UTCCP `int32` SF，非 EP 重排 `SWIZZLE_32_4_4`），以及合成测试的小规模 BF16/MXFP4 权重。

返回 [Python GPU Worker 总览](gpu-worker.md) · [多模态推理架构](multimodal.md) · [KDA-over-EP 跨 DP/EP 头分片](kda-over-ep.md) · [Attention 与显存自治](attention-cache.md) · [GPU / 共享 DRAM 物理池](kv-pool.md) · [DSpark 专有设计](dspark.md)
