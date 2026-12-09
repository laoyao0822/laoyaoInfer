# Attention 与显存池自治

> **这篇文档讲什么**：Python Worker 如何按模型架构拆分 `attention/` 后端，消费 `kv_pool/` 提供的零拷贝 GPU 物理池视图，并自治本组的块表/状态表与算子元数据。  
> **核心设计**：底层物理显存/共享内存分配收口到 [kv_pool](kv-pool.md)；C++ 控制面只认 3 种抽象缓存生命周期（`Full` / `SWA` / `LinearState`），Python `attention/` 按**模型架构**拆分独立文件；顶层不设通用 `WorkerBlockTable`，避免 Python 字典与 GPU Tensor 之间双份记账。

## 按模型架构拆分后端

不同模型架构的 Attention / Linear Attention 拥有完全不同的物理 Tensor 形态与内核（如 KDA 的 3 路 conv1d 状态 + full-rank gate、GDN 的合并 qkv conv1d、MLA+DSA 的稀疏索引器 K cache），不硬揉进单一通用后端：

```text
python/laoyao_infer/attention/
├── base.py            # AttentionBackend 接口 + 极薄 paged(FullSlotDelta) / linear(LinearStateDelta) 槽位基类
├── full_attn.py       # 标准 MHA / GQA（首版必做）
├── swa_attn.py        # [按需] 滑窗 SWA
├── mla_attn.py        # [按需] 纯 MLA（无 DSA 索引器）
├── mla_dsa_attn.py    # [按需] MLA + DSA 稀疏索引（含 indexer K cache）
├── kda_attn.py        # [按需] KDA（Kimi Delta Attention）
└── gdn_attn.py / ...  # [按需] 其他 Linear Attention（GDN / Mamba2 / ShortConv）各自平级新增
```

- 某模型架构独有的极特殊变体，可直接放在对应 `models/<arch>/` 下实现 `AttentionBackend`，不污染公共 `attention/`。
- 多层共享同一 `local_group_id` 时复用同一份后端与块表/状态表，避免按层重复存储。

## 每个后端自治的 3 块资产

| 资产 | Full / MLA / SWA 后端 | KDA / GDN / Mamba2 后端 |
| --- | --- | --- |
| **物理池视图** | 通过 `hbm_pool.view_as(...)` 零拷贝绑定统一 `Layer-First` 页式 KV/Indexer 视图（如 Full/GQA 单层形状 `[num_blocks+1, 2, page_size, H_kv, D]`，**槽 0 预留作 padding sink**） | 通过 `hbm_pool.view_as(...)` 零拷贝绑定 `(conv_state, ssm_state)` 槽位视图，**槽 0 预留作 padding sink** |
| **块表 / 状态表** | 2D `int32[max_reqs, max_blocks]` GPU 块表（SWA 附带 `slot_base`），直接消费 `FullSlotDelta` / `SwaSlotDelta` | 1D `int32[max_reqs]` `working_slot` 与 `restore_from` 索引表，直接消费 `LinearStateDelta` |
| **算子元数据** | 按本步 `req_slots` gather 块表并算写入槽 `slot_mapping` | 按本步 `req_slots` gather `working_slot` 与 COW 拷贝清单 |

后端**不认识 `request_id`**，只按 `RequestSlots` 分配的稳定整数 `req_slot` 索引行（退场时由 `ModelRunner` 通知释放对应行）。底层 GPU HBM 与跨进程共享 Host DRAM 物理池统一由 [kv_pool](kv-pool.md) 管理（同构 `Layer-First` 连续字节池，天然支撑 per-layer 异步传输与未来 `laoyaoOps` 批量搬运）。

## 共享前缀与 COW 处理

与 C++ [KvDeltaPlanner 与流水线](../engine/kv-delta-planner.md) 配合，共享前缀对 5 个输入张量完全透明：

- **Full / MLA 组（零拷贝共享）**：多条请求命中同一前缀页 `P10` 时，各自 `block_table[req_slot]` 直接指向同一物理页 `P10`；本步新算 token 由 `positions` 映射到独占尾页写入，绝不污染只读共享页。
- **LinearState / KDA 组（原生双槽 COW 与顺路快照导出）**：只读快照 `restore_from` 不可原地改写；KDA 核原生支持 `in_state_indices = restore_from`、`out_state_indices = working_slot` 单步零拷贝读旧写新（既用于前缀命中恢复，也用于 Decode 跨边界双槽轮转，全在 Full CUDA Graph 内执行），下一步收到 `clear_restore_from = True` 后恢复原地更新；Prefill 步收到一次性 `checkpoint_offset` / `checkpoint_slot` 时直接透传 `laoyaoOps` 算子顺路导出快照（[LinearState 前缀快照](../kv_manager/linear-state-snapshot.md)）。[Python GPU Worker 总览](gpu-worker.md) · [GPU / 共享 DRAM 物理池](kv-pool.md) · [Kimi K3.1 Pro 接入](kimi-k3.md) · [Plan 翻译与同步执行](plan-execution.md)
