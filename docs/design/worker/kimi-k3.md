# Kimi K3.1 Pro 与 laoyaoOps 接入设计

> **这篇文档讲什么**：Python GPU Worker 接入独立算子库 `laoyaoOps`（Blackwell SM103 AOT `.so` + TVM-FFI）及 Kimi K3.1 Pro（`KimiLinearForCausalLM` / `KimiK31ForConditionalGeneration` 纯语言骨干）的模块划分、物理池布局与分阶段落地计划。  
> **核心原则**：已由 `laoyaoOps` 覆盖的算子一律直调 AOT 核、Fail-Fast 零静默回退；所有新能力按高内聚模块平级拆分（`layers/`、`attention/`、`models/`），不向既有文件堆砌。

## 模块划分与算子映射

```text
python/laoyao_infer/
├── layers/
│   ├── activation.py     # SiLUAndMul / SiTUAndMul -> laoyao_ops.{silu,situ}_and_mul
│   ├── norm.py           # RMSNorm / LayerNormFP32 / FusedRMSNormGated / AttnResidual -> laoyao_ops
│   ├── sampler.py        # GreedySampler -> laoyao_ops.argmax_sample
│   ├── linear.py         # 全量直调 skinny_bf16_gemm（支持融合 residual），含 ReplicatedLinear 与 reduce_results=False
│   └── latent_moe.py     # LatentMoE（Latent Down/Up + MXFP4 路由专家 + Shared Experts 融合 residual 单次 AllReduce）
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
| KDA 线性注意力（69 层） | `attention/kda_attn.py` | `kda_causal_conv1d_prefill`、`kda_chunk_prefill`、`kda_fused_decode`、`fused_rmsnorm_gated` | Decode 单核融合 `f_b_proj + conv1d + gate + L2Norm + step + o_norm`；原生双槽零拷贝 COW |
| MLA + DSA 稀疏注意力（24 层） | `attention/mla_dsa_attn.py` | `dsa_fused_prologue`、`mla_kv_cache_insert`、`mla_q_concat_quant`、`dsa_indexer_q_quant_fold`、`dsa_indexer_k_gather`、`dsa_fused_mqa_topk_prefill`、`dsa_indexer_mqa_logits_{prefill,paged}`、`dsa_topk_select`、`sparse_mla_index_remap`、`dense_mla_fwd`、`sparse_mla_fwd`、`mla_value_gate` | 权重吸收（加载期将 `kv_b_proj` 拆为连续 `W_UK` / `W_UV^T`）；短上下文直走 `dense_mla_fwd`，长上下文走完整 SM103 DSA Indexer → TopK → Remap → `sparse_mla_fwd` → 融合 `mla_value_gate` |
| Greedy 采样 | `layers/sampler.py` | `argmax_sample` | 替代 `torch.argmax` |

## 物理 KV/状态池布局与混合显存预算

两种新后端完全复用统一的 `Layer-First` 连续字节池 `[num_layers, num_blocks + 1, page_bytes_per_layer]`（0 号槽为 padding sink，C++ `PageId p -> p + 1`），确保 HBM ↔ HostDRAM `KVTransfer` 按页单次原子搬运：

1. **`KdaBackend`（`CacheGroupKind.LINEAR_STATE`，`checkpoint_interval = 16`）**：
   - 每层每槽连续打包 `[ssm_state | conv_state]`：
     - `ssm_state`：`[H_local, 128, 128]` FP32（`H_local × 65536 B`）
     - `conv_state`：`[3, 3 × H_local × 128]` BF16（`SD` 布局，`H_local × 2304 B`）
   - `page_bytes_per_layer = H_local × 67840 B`（256B 对齐且 FP32 元素跨度 `H_local × 16960` 严格被 16 整除），`ssm_state[l]` 与 `conv_state[l]` 均为**零拷贝 strided 视图**。
   - **原生双槽 COW**：`LinearStateTableMixin` 维护 1D GPU `working_slot` / `restore_from` 表；首步命中快照时直接以 `in_state_indices = restore_from`、`out_state_indices = working_slot`、`has_initial_state = True` 传入 KDA 核，**无需额外拷贝核**；新请求 `start_pos == 0` 且无快照时 `has_initial_state = False`；`Dummy` 步槽 0 自动跳过写入。
2. **`MlaDsaBackend`（`CacheGroupKind.FULL`，`tp_shared_kv() = True`）**：
   - 每层每页按 16B 对齐连续打包 `[mla_page | idx_page]`，通过 `torch.as_strided`（`stride(0) = page_bytes_per_layer`）直接暴露零拷贝 3D 视图 `mla_caches[l]` 与 `idx_caches[l]` 供 SM103 AOT 核按 `block_stride_bytes` 寻址，**无需修改 C++ `KVManager`/`KVTransfer`**：
     - `mla_page`：`[page_size, 576]` BF16（`1152 B/tok`）、`FP8_E4M3`（`576 B/tok`）或 `FP8_DS_MLA`（`656 B/tok`）
     - `idx_page`：block-planar 量化 Indexer K，`FP8_E4M3`（`132 B/tok`）或 `MXFP4`（`68 B/tok`，无 DSA 时 0 字节）
   - 跨 TP 共享完全一致的 KV 字节（HostDRAM `tp_shared = True` 不重复占内存），NIXL 跨实例按页搬运一次带走 MLA + Indexer 两段数据。
3. **混合组显存预算（`KVPoolStore.build_worker_spec`）**：
   - 真实 Kimi K3.1 Pro（TP=8）中，KDA 单槽占 `53.6 MiB`（每请求仅需 1 个工作槽 + 少量前缀快照），而 MLA+DSA 单页仅 `0.47 MiB`（BF16+FP8，若切 FP8+MXFP4 更降至 `0.24 MiB`，随上下文线性增长）。
   - 同时存在 `LINEAR_STATE` 与页式组（`FULL`/`SWA`）时，先按 `max_reqs`（预留前缀快照余量）给 `LINEAR_STATE` 组分配槽数，再将剩余 HBM 全量分给页式组，避免线性状态槽位饿死 MLA 页池；单组模型保持原有公式不变。

## Latent MXFP4 MoE 并行与通信融合

- **8× L20D（274 GiB/卡）部署可行性**：1.45 TB 权重中 ~1.44 TB 为 92 层 × 896 专家 MXFP4 权重。无论采用纯 TP（`dp=1, tp=8, ep=1`）、旗舰 DP+EP（`dp=8, tp=1, ep=8`）或混合 DP+TP+EP（`dp=4, tp=2, ep=8`），每卡均仅载入 112 个专家 ≈ `180 GiB` + ~`10 GiB` 稠密权重 = ~`190 GiB`/卡，留出 ~`80 GiB` HBM 给 KV/激活；加载流按 `[expert_offset, expert_offset + num_local_experts)` 跳过非本卡专家，零冗余显存峰值。
- **两种专家并行路径（共享同一套 `SWIZZLE_32_4_4` 权重布局）**：
  1. **`ep_size == 1`（TP 域专家分片）**：各卡分别算本卡专家 `mxfp4_moe_{prefill,decode}`（非本卡路由自动填 0）→ `routed_expert_up_proj(local_routed)`，再将 `routed_up` 作为 `residual` 融合进 `shared_experts.down_proj(reduce_results=False, residual=routed_up)`，最后执行**单次 `tp_all_reduce`**（92 层省去 92 次 NCCL AllReduce 与 92 次独立残差加）。
  2. **`ep_size > 1`（DP+EP / TP+EP 融合 `mxfp4_mega_moe`）**：`ParallelState` 按 `(pp, cp)` 阶段内 `(dp, tp)` 展开构建 `ep_group`（要求 `ep_size | dp_size * tp_size` 且 `tp_size | ep_size`，单机 NVLink `ep_size <= 8`）；`ModelRunner` 在 `probe_worker_spec()` 前为全部 92 层 MoE 分配**单份共享双缓冲 `MegaMoESymmBuffer`**（计入精确显存预算并在 `close()` 同步释放）；C++ `EpMetaPlanner`（`PlannerPhase::ExecutionMeta`）在规划期为每个 EP 组写入可选 `EpStepMeta`（零运行期 GPU 同步，`Dummy` 域全行置 `is_padding=True`，超长步自动锁步分块）；混合 `tp_size > 1` 时先跨 TP 切分 token 进 `mxfp4_mega_moe` 再在紧凑 latent 维 `tp_all_gather`，仅 `tp_rank == 0` 将 `routed_up` 作为 `residual` 融合进 `shared_experts.down_proj` 后共享单次 `tp_all_reduce`。
- **权重兼容**：同时支持加载真实 checkpoint 的 `language_model.` 前缀、`A_log` 末尾 0 填充裁剪（`[128] -> [96]`）、`kv_b_proj` 加载期直接切片为权重吸收态 `W_UK [H_local, 128, 512]` 与 `W_UV^T [H_local, 128, 512]`（零额外 HBM）、预量化 `w{1,2,3}.weight_packed` + `weight_scale`（原地 `SWIZZLE_32_4_4` 重排），以及合成测试的小规模 BF16/MXFP4 权重。

## 分阶段实施路线

1. **Phase K1（算子底座与 LatentMoE，已完成）**：`gc003` 配齐 `tvm_ffi` + `laoyaoOps` SM103 `.so`；落地 `activation.py` / `norm.py` / `sampler.py` / `linear.py`（`skinny_bf16_gemm` + 融合 residual）/ `latent_moe.py`。
2. **Phase K2（KDA 与 SM103 AOT MLA+DSA 后端，已完成）**：落地 `LinearStateTableMixin`、`kda_attn.py`、权重吸收 `mla_dsa_attn.py`（完整 SM103 AOT DSA Indexer + Sparse/Dense MLA + `mla_value_gate`）与混合池预算，覆盖全格式/全分支数值等价验证。
3. **Phase K3（DP+EP `mxfp4_mega_moe` 与全链路 E2E，已完成）**：补齐 C++ `ParallelTopology::ep_group_of()`、`EpMetaPlanner`（`optional<EpStepMeta>`）、Python `ParallelState.ep_group` 与 `LatentMoE` `mxfp4_mega_moe`；在 L20D 上跑通 Mini-K3.1p 单卡、TP=2、DP=2 EP=2、DP=2 TP=2 EP=4、DP=1 TP=2 EP=2、C++ `InstanceRuntime` 多 DP gRPC E2E 及 2-GPU NIXL 跨实例搬运；下一步接通 Python Full CUDA Graph 与真实 8× L20D `/mnt/beegfs/models/Kimi-K3.1-Pro` 端到端推理。

返回 [Python GPU Worker 总览](gpu-worker.md) · [Attention 与显存自治](attention-cache.md) · [GPU / 共享 DRAM 物理池](kv-pool.md) · [DSpark 专有设计](dspark.md)
