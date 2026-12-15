# 多模态推理架构设计（Kimi K3.1 Pro Vision + 通用 `mm-hash`）

> **这篇文档讲什么**：`laoyaoInfer` 多模态（当前聚焦 `KimiK31ForConditionalGeneration` 图像理解，协议与控制面天然兼容视频/音频与 EPD 预编码 embedding）的端到端架构设计，涵盖控制面模型无关的 `MultimodalItem` / `MultimodalSpan` 抽象、`BlockHashChain` 多模态前缀缓存哈希（`mm-hash`）、前缀命中免编码与跨 Chunk `MultimodalEmbedCache`、`MoonViT3d + PatchMergerV2` 视觉编码模块以及与 `PCP8` / `HiSparse` / `DSpark MTP` / 双向 `PD 分离` 的零侵入协同。  
> **核心设计**：C++ 控制面（`config` / `scheduler` / `kv_manager` / `engine` / `kv_transfer`）**完全不感知像素、图像库或具体视觉模型结构**，仅收敛为通用的 `(mm_hash, offset, length)` 区间元数据与不透明 `payload` 字节块；所有视觉编码、LRU 特征缓存与 `inputs_embeds` 拼接高内聚收口在 Python Worker 独立模块中。因为 Kimi K3.1 Pro 语言骨干使用标准 1D `positions`（NoPE MLA + KDA，非 3D M-RoPE），完成 Layer 0 前的 embedding 替换后，**96 层 LLM、PCP8 Zigzag、HiSparse、DSpark MTP、Full CUDA Graph 与跨机 NIXL 传输全部零改动复用**。

---

## 一、端到端数据流与模块边界

```mermaid
flowchart LR
    subgraph GW["Gateway / 独立预处理层 (Python)"]
        PROC["KimiK3VisionProcessor\nNaViT Resize + Patchify + SHA-256 mm_hash\n展开 <|media_pad|> (163605) 与 MultimodalItem"]
    end

    subgraph PNODE["P 实例 (role=prefill / hybrid · PCP8)"]
        P_IO["RequestServer / ActiveRequest\n校验 MultimodalItem (hash=32B, 有序不重叠)"]
        P_KV["KVManager · BlockHashChain\n重叠页混入 (mm_hash, rel_offset, len)\nPrefixManager 零改动复用"]
        P_ENG["Engine · NewRequestExec\n前缀已覆盖图自动裁剪 (免 IPC / 免编码)"]
        P_WK["Worker · multimodal.py + kimi_k3_vision.py\nMoonViT3d (27L) + PatchMergerV2 (0.84 GiB)\nCP 轮询并行编码 + GPU Embed LRU Cache\n按本地 Zigzag positions 原地拼接 inputs_embeds"]
        P_IO --> P_KV --> P_ENG --> P_WK
    end

    subgraph DNODE["D 实例 (role=decode · DP8 HiSparse + L2)"]
        D_IO["RequestServer\n仅收 MultimodalSpan (payload 为空)\n0 视觉权重加载 · 0 侵入 Full CG"]
        D_KV["KVManager · BlockHashChain\n与 P 产出字节全等的 BlockHash[]\n无缝支持多轮 D->P PrefixPull"]
        D_IO --> D_KV
    end

    PROC -->|"Turn 1 Submit (tokens + mm_items[payload])"| P_IO
    PROC -->|"Turn 1 Handoff (tokens + mm_spans, 无 payload)"| D_IO
    P_WK ==>|"NIXL P->D (KVTransfer 0 改动)"| D_KV
    D_KV -.->|"Turn 2 D->P PrefixPull (按 mm-hash BlockHash[])"| P_KV
```

### 各层职责与零侵入边界

| 模块层 | 职责 | 改动面 |
| --- | --- | --- |
| **Gateway / 预处理工具**（`python/laoyao_infer/multimodal/`） | 图像解码、NaViT 动态分辨率缩放与 patchify、展开 `<\|media_begin\|>...<\|media_pad\|>...<\|media_end\|>`、计算 32B SHA-256 `mm_hash` 与打包 `payload` | 新开独立预处理模块，不进入 C++ 与 Worker 热路径依赖 |
| **gRPC 与请求层**（`csrc/scheduler/request/`） | `SubmitRequest` / `GatewayRequest` 增加可选 `repeated MultimodalItem` 透传与 fail-fast 校验 | 小幅扩展，纯文本留空零开销 |
| **`KVManager` 哈希链**（`csrc/kv_manager/prefix_manager/block_hash.{h,cpp}`） | `BlockHashChain::extend(tokens, mm_spans)` 将重叠多模态指纹混入对应整页 SHA-256 | 仅改哈希编码，**`PrefixManager` / `KVAllocator` 0 改动** |
| **`Engine` 与 IPC 通道**（`csrc/engine/`） | 按 `initial_begin` 裁剪已被前缀命中的 `mm_items`，仅在 `NewRequestExec` 下发未命中项 | 仅扩展 `NewRequestExec` 与 `wire_codec` |
| **`KVTransfer`**（`csrc/kv_transfer/`） | 跨实例 `P→D` / `P→P` / `D→P` 复用链式 `BlockHash[]` | **0 改动** |
| **Python Worker 视觉执行**（`models/kimi_k3_vision.py`、`worker/multimodal.py`） | 加载 168 个 BF16 视觉权重（`role=decode` 跳过）、解包 `payload`、多图 CP 并行编码、`MultimodalEmbedCache`、按 `local_positions` 替换 `inputs_embeds` | 高内聚新开 2 模块，`kimi_k3.py` / `model_runner.py` 极薄接入；**Attention / HiSparse / DSpark / Full CG 0 改动** |

---

## 二、核心抽象与接口收敛

### 1. 控制面值类型（模型无关）

控制面仅引入两个平级值类型，彻底消除对具体模态（图像/视频/音频）或张量格式的耦合：

```cpp
// 轻量多模态区间元数据（48 B/项）：供 BlockHashChain、KVManager 与 Decode 实例使用。
struct MultimodalSpan {
    BlockHash mm_hash{};       // 32 字节 SHA-256 内容指纹（由预处理层按原图或归一化像素计算）
    std::size_t offset = 0;    // 在 prompt_token_ids 中的起始下标
    std::size_t length = 0;    // 占据的连续占位 token 数（必须 > 0）
    bool operator==(const MultimodalSpan&) const = default;
};

// 完整多模态输入项：仅在 Prefill/Hybrid 入口与未命中前缀的 NewRequestExec 上携带不透明 payload。
struct MultimodalItem {
    MultimodalSpan span;
    std::string payload;       // 不透明二进制负载，仅由 Python Worker 侧编解码
};
```

- **gRPC 协议扩展**（[request_service.proto](../../../csrc/scheduler/request/request_io/server/request_service.proto)）：
  - `SubmitRequest` 新增 `repeated MultimodalItem multimodal_items = 8;`（`bytes mm_hash = 1; uint64 offset = 2; uint64 length = 3; bytes payload = 4;`）。
- **语义收敛与 PD 分离**：
  - `entry_stage == STAGE_PREFILL`：`multimodal_items` 中每项 `payload` **必须非空**；
  - `entry_stage == STAGE_DECODE`：`payload` **允许为空**（Gateway 仅透传 48B `MultimodalSpan`，供 `D` 实例算出与 `P` 完全一致的多模态 `BlockHash[]`，支撑后续多轮 `D→P PrefixPull`）；
  - `role == decode` 实例在 Worker 启动期**完全跳过加载 `vision_tower` 与 `mm_projector`**，且 `NewRequestExec` 永不下发 `payload`。

### 2. 不透明 `payload` 二进制封装（Python 侧自描述）

`payload` 由 `python/laoyao_infer/worker/multimodal.py` 统一编解码，首字节为 `payload_kind`（小端序），天然兼容未来 **EPD 分离（独立视觉编码节点直传预编码 embedding）**：

| `payload_kind` | 名称 | 载荷格式 | 用途 |
| --- | --- | --- | --- |
| `1` | `KimiK3VisionPatches` | `grid_thw: int32[3]`（`t, h, w`）+ `dtype_code: u8`（`bf16/fp32/fp16`）+ `patch_size: u16`（16B 对齐头）+ 连续 `pixel_values` 原始字节（形状 `[t*h*w, 3, P, P]`） | Kimi K3.1 Pro 标准图输入（单张 2K 高清图 ~1024 token / 4096 patch 约 4.8 MB BF16） |
| `2` | `PrecomputedEmbeds`（预留） | `dtype_code: u8` + `rows: u32` + `hidden: u32` + 连续 `[rows, hidden]` 字节 | 未来 EPD 分离直传投影后视觉特征，零改 C++ 协议 |

---

## 三、多模态 Prefix Cache Hash（`mm-hash`）

由于不同图片在 `prompt_token_ids` 中均展开为相同的 `<|media_pad|>`（`163605`），纯 token 级哈希会导致不同图片发生严重的跨图前缀碰撞。

### 1. `BlockHashChain` 扩展编码规则

在 [block_hash.h](../../../csrc/kv_manager/prefix_manager/block_hash.h) / [block_hash.cpp](../../../csrc/kv_manager/prefix_manager/block_hash.cpp) 中，为 `BlockHashChain::extend` 增加可选 `mm_spans` 参数（默认空，保持所有现有调用点零改动）：

```cpp
void extend(std::span<const std::int32_t> tokens,
            std::span<const MultimodalSpan> mm_spans = {});
```

对每个新增整页 `page`（覆盖逻辑区间 `[page_start, page_end)`，其中 `page_start = page * page_size`，`page_end = page_start + page_size`）：

1. **无重叠页**（不存在满足 `span.offset < page_end && span.offset + span.length > page_start` 的 `span`）：
   - 保持现有字节布局 **`[tag=1 (1B) | parent_hash (32B) | page_tokens (page_size × u32 LE)]`** 100% 不变；
   - **纯文本请求零额外开销、哈希字节 100% 向后兼容**；含图请求中图片之后的纯文本页通过链式 `parent_hash` 自然继承前置图片的全部指纹。
2. **存在重叠页**（按 `offset` 递增收集本页全部重叠区间 `overlaps`）：
   - 使用独立域标签 `tag = 2`（与纯文本页 `tag = 1` 域隔离，杜绝任何跨类型碰撞）；
   - 编码为 **`[tag=2 (1B) | parent_hash (32B) | page_tokens (page_size × u32 LE) | overlap_count (u32 LE) | { mm_hash (32B) | rel_offset (i64 LE) | span_length (u64 LE) } × overlap_count]`**，其中 `rel_offset = static_cast<int64_t>(span.offset) - static_cast<int64_t>(page_start)`；
   - **为什么必须编码 `rel_offset` 与 `span_length`**：
     - 同一张图出现在页内不同偏移时生成不同哈希，避免错位命中；
     - 跨多页的大图在每页拥有不同的 `rel_offset`（如 `+12`, `-52`, `-116`, ...），且截断长度不同的同指纹段亦严格区分；
     - 全字段固定小端编码，跨进程/跨主机 `P↔D` 计算结果严格字节全等。

### 2. `KVManager` 与多轮 `D→P` 透传

- `KVManager::Request`、`KVManager::StepRequest`、`KVManager::block_hashes()` 与 `KVManager::prefix_hits_by_pools()` 增加可选 `std::span<const MultimodalSpan> mm_spans = {}`，透传给 `BlockHashChain::extend(tokens, mm_spans)`；
- `PrefixManager`、`KVAllocator`、`EvictionPolicy`、`TransferManager`、`TransferPlanner` 与 `KVTransferService` **均只消费 `BlockHash` / `BlockHash[]`，全程零改动**；
- 多轮含图对话在 `P(PCP8) ↔ D(DP8 HiSparse + L2)` 间通过完全一致的 `mm-hash` 链实现：
  - Turn 1：`P` 编码图片并缓存含图前缀 → `D` 凭 `mm_spans` 建同构哈希链并解码生成新内容；
  - Turn 2：`P` 携带含图 `BlockHash[]` 向 `D` 发起 `PrefixPull`，直接拉回 Turn 1 的 Decode 增量并命中包含图片在内的完整前缀，**Turn 1 图片无需重传 `payload` 也无需重跑 Vision Encoder**。

---

## 四、调度、前缀命中免编码与跨 Chunk 特征缓存

### 1. 前缀命中自动裁剪（`Engine` 层）

`Engine` 在 `StepPlanPipeline` 中为新入场请求构建 `NewRequestExec` 时，已知该请求的实际起算位置 `initial_begin = item.begin`（已跳过本地 Radix 或远端 `PrefixPull` 命中的前缀）：

- 仅筛选满足 **`item.span.offset + item.span.length > initial_begin`** 的 `MultimodalItem` 写入 `NewRequestExec::multimodal_items`；
- 已被前缀完全覆盖的图像（`offset + length <= initial_begin`）直接丢弃，**不走 IPC 序列化、不占用 Worker 显存、不触发 Vision Encoder**；
- `cached_requests`（后续 Prefill chunk 与 Decode 步）不再重复携带 `multimodal_items`。

### 2. Worker 侧 `MultimodalEmbedCache` 与跨 Chunk 切片

当单张大图被 Chunked Prefill 切分到相邻两个 Prefill chunk（如 Chunk 1 覆盖 `[0, 8192)` 含图前半段，Chunk 2 覆盖 `[8192, 16384)` 含图后半段），或并发多条请求复用同一张图时：

- **请求槽位登记（`RequestSlots`）**：新请求入场时登记本请求未命中的 `mm_spans` 及待编码 `payload`（退场 `finished_request_ids` 时统一释放对应槽位与 pin 计数）；
- **GPU Embedding LRU Cache（`MultimodalEmbedCache`）**：
  - 按 `mm_hash`（32B）缓存投影后的视觉特征张量 `[length, text_hidden_size]`（BF16；1024-token 高清图仅占 `1024 × 7168 × 2 B = 14 MiB`），默认容量上限 `512 MiB`（可缓存 ~35 张高分辨率大图，占用可忽略且受 LRU 严格封顶）；
  - 活跃请求持有的 `mm_hash` 带引用计数 pin，确保跨 Chunk 期间**绝不会被中途淘汰**，并在编码落入缓存后**立即释放该请求的原始 `payload` 字节**；
  - 首次进入重叠 chunk 时触发一次 Vision 编码并写入缓存；后续 chunk 或同图并发请求直接 O(1) 命中并按 `[slice_start, slice_end)` 零拷贝切片复用。

---

## 五、Kimi K3.1 Pro 视觉编码与 `PCP8` 协同

### 1. `MoonViT3d` + `PatchMergerV2` 精确结构（`models/kimi_k3_vision.py`）

严格对齐真实 checkpoint `/mnt/beegfs/models/Kimi-K3.1-Pro` 的 168 个 BF16 权重（共 ~0.84 GiB，`model-00095/00096`）：

| 组件 | 权重键（checkpoint） | 维度与计算 |
| --- | --- | --- |
| **Patch Embed** | `vision_tower.patch_embed.proj.weight` (`[1024, 3, 14, 14]`) | 非重叠 14×14 patch 线性投影（无 bias，等价 `[N_patches, 588] @ W^T` 单次 GEMM） |
| **2D 插值位置编码** | `vision_tower.patch_embed.pos_emb.weight` (`[64, 64, 1024]`) | `divided_fixed`：按每张图 `(h, w)` 对 `[1, 1024, 64, 64]` 做 `bilinear`（`align_corners=False`）双线性插值并加到 patch 隐态 |
| **27 层 ViT Encoder** | `vision_tower.encoder.blocks.{0..26}.{norm0,norm1,wqkv,wo,mlp.fc0,mlp.fc1}.weight` | `hidden=1024`, `qkv=1536`（12 heads × 128, `wqkv=[4608, 1024]`, `wo=[1024, 1536]`）, `mlp=4096`（原地 `laoyao_ops.gelu(..., approximate="tanh")`）, 无 bias；全 27 层残差加与 RMSNorm 合并为 `laoyao_ops.fused_add_rmsnorm`（`H=1024` 静态特化）；`rotary_embedding` 2D RoPE + 单核 `laoyao_ops.varlen_mha_fwd(is_causal=False)` 零拷贝消费 strided `q/k/v` |
| **Final Norm & Spatial Merge** | `vision_tower.encoder.final_layernorm.weight` (`[1024]`) | 与末层 MLP 残差融合进 `fused_add_rmsnorm` 后，由单核 `laoyao_ops.vision_patch_merge` 完成 `sd2_tpool`（`merge_kernel_size=[2, 2]`）空间 2×2 拼接与时序均值池化（2D 图像/3D 视频统一输出 `[N_merged, 4096]`） |
| **PatchMergerV2 Projector** | `mm_projector.{proj.0,proj.2,post_norm}.weight` | `Linear(4096→4096, no bias) → 原地 laoyao_ops.gelu → Linear(4096→7168, no bias) → 原地 laoyao_ops.rmsnorm(7168, eps=1e-5)` |

- **SM103 `laoyaoOps` AOT 全栈加速**：
  - `rmsnorm` / `fused_add_rmsnorm`（`H=1024` 静态特化）：首层 `rmsnorm` 起步，27 层内 54 处 `residual += delta` + `RMSNorm` 全部原地融合并复用 `attn_out`/`mlp_out` 输出缓冲，末层直融 `final_layernorm`，`mm_projector.post_norm` 原地执行；
  - `rotary_embedding(..., is_neox_style=False)`：将 2D 网格预计算为扁平 FP32 `cos_sin_cache`，单次原地旋转 packed `q`/`k` 零拷贝视图；
  - `varlen_mha_fwd(..., is_causal=False)`：SM103 tcgen05 双向变长 FlashAttention，单核零拷贝直吃 strided `xqkv[:, 0/1/2]`，彻底消除逐图 Python 循环与 `transpose/copy_` 开销；
  - `gelu(..., out=...)`：27 层 ViT MLP（`approximate="tanh"`）与 `mm_projector` 全部原地 BF16 激活，零额外中间缓冲；
  - `vision_patch_merge`：单核融合 `sd2_tpool` 2×2 空间聚拢拼接（`max_t == 1` 走 2D 位精确快路径）与时序均值池化（`max_t > 1` 走 3D FP32 累加）。

### 2. LLM 主干接入与 `PCP8` 并行编码

- **`KimiK3Model.forward` 极简接入**（[kimi_k3.py](../../../python/laoyao_infer/models/kimi_k3.py)）：
  ```python
  def forward(self, input_ids: torch.Tensor, positions: torch.Tensor,
              *, inputs_embeds: Optional[torch.Tensor] = None) -> torch.Tensor:
      hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
      ...
  ```
  因为 Kimi K3.1 Pro 语言模型采用标准 1D `positions`（无 M-RoPE），`inputs_embeds` 替换后全部 96 层（69 KDA + 24 MLA/DSA + LatentMoE + Block AttnRes）与 `DSpark` 5 层 `aux_hidden` **100% 透明复用**。
- **与 `PCP8` 协同（低显存 + 多图并行加速）**：
  1. **跨 CP 轮询并行编码**：当 `cp_size > 1` 时，所有 CP rank 对本步缺失图像按 `idx % cp_size == cp_rank` 轮询分工仅编码属于自己的子集（单图由 rank 0 编码，多图最高 `CP×` 视觉编码吞吐），随后经 `cp_group` `dist.broadcast` 同步投影后的紧凑 `[length_i, 7168]` 特征（单图 14 MiB 在 900 GB/s NVLink 上仅 ~15 µs）并存入本地 `MultimodalEmbedCache`。
  2. **按本地 Zigzag 切片原地替换**：无论 `cp_size == 1` 还是 `cp_size > 1`，每张卡仅对自己即将送入 `self.model()` 的 `exec_batch`（`PCP` 下已是长度 `1/CP` 的 `local_batch`）执行 `embed_tokens(exec_batch.input_ids)`，再遍历与本步有交集的 `mm_spans`，按 `exec_batch.positions`（非 padding 有效行）原地把落入 `[span.offset, span.offset + span.length)` 的行替换为 `mm_embed[pos - span.offset]`——**绝不构造全序列 `[T_global, 7168]` 中间张量**。
- **独立预处理模块（`python/laoyao_infer/multimodal/kimi_k3_processor.py`）**：
  - 复现官方 `navit_resize_image`（`patch_size=14, merge_kernel_size=2`）、归一化、`navit_patchify`、`make_image_prompt`（`<|media_begin|>image WxH<|media_content|><|media_pad|>×N<|media_end|>`），并输出 `(prompt_token_ids, list[MultimodalItem])`，供 Gateway、客户端与离线验证脚本直接调用。

---

## 六、Fail-Fast 校验规则

遵循零防御性冗余与 Fail-Fast 原则，所有非法多模态输入在入口即刻拒绝：

| 校验点 | 规则 | 失败行为 |
| --- | --- | --- |
| `RequestServer`（gRPC 入站） | `mm_hash.size() == 32`；`length > 0`；`offset + length <= prompt_token_ids.size()`；按 `offset` 严格有序且互不重叠；`STAGE_PREFILL` 须 `payload` 非空 | 拒绝请求（`INVALID_ARGUMENT`） |
| `BlockHashChain::extend` | 若已建链的请求续算新页，`mm_spans` 须有序不重叠且不篡改已哈希历史页 | 抛出 `std::invalid_argument` |
| Worker 模型能力校验 | 纯文本模型或 `role == decode`（未加载 `vision_tower`）收到非空 `multimodal_items` | 显式抛 `ValueError`（fail-fast） |
| Worker `payload` 与占位校验 | `payload_kind` 合法；`grid_thw` 推导 token 数 `(h // merge_h) * (w // merge_w) == span.length`；`prompt_token_ids[offset : offset + length]` 全部等于 `media_placeholder_token_id`（`163605`） | 显式抛 `ValueError` |
| Decode / CUDA Graph 隔离 | `role == decode` 不加载 Vision 权重；Decode / Dummy / `GraphMode.FULL` 步永不进入视觉编码路径（`inputs_embeds = None`） | 零开销、零干扰 |

---

返回 [设计文档导航](../README.md) · [Kimi K3.1 Pro 接入设计](kimi-k3.md) · [PCP 长上下文并行](pcp.md) · [HiSparse 分层稀疏卸载](hisparse.md) · [PrefixManager 前缀复用](../kv_manager/prefix-manager.md) · [ExecutionPlan 与 WorkerChannel](../engine/execution-plan.md)
