# GPU / 共享 DRAM 物理 KV 池

> **这篇文档讲什么**：GPU HBM 池与跨进程共享 Host DRAM 池的创建归属、C++ `memfd` + `SCM_RIGHTS` 分发机制、统一 `Layer-First` 同构字节池布局，以及与 `attention/`、`laoyaoOps` 的接口边界。  
> **核心设计**：GPU 池由各 Worker 进程在本地 CUDA Context 分配，共享 Host DRAM 池由 C++ `Engine` 父进程通过 `memfd_create`（可选 2MB/1GB HugeTLB）统一创建、单次多线程并行预触页后随 `InitKV` 经 `SCM_RIGHTS` 分发 `fd`，各 Worker 自动探测底层页大小并完成 `mmap` + 对齐分块 `cudaHostRegister`（4 KiB 页额外 `mlock`）；所有池在 `python/laoyao_infer/kv_pool/` 下统一抽象为 `Layer-First` 连续 `uint8` 字节池，与上层 Attention 算子及未来 `laoyaoOps` 搬运算子彻底解耦。

## 模块分层与无环依赖

```text
csrc/engine/worker_channel/
└── shared_memory_region.{h,cpp}   # Linux memfd_create（可选 2MB/1GB HugeTLB）+ ftruncate + 单次多线程并行预触页（Engine 侧零 CUDA 依赖）

python/laoyao_infer/kv_pool/
├── __init__.py                    # 导出 SharedPinnedBuffer、PhysicalKVPool、KVPoolStore
├── host_memory.py                 # SharedPinnedBuffer：fstatvfs 自动识别页大小 + mmap + 对齐分块 cudaHostRegister（4 KiB 额外 mlock）
└── pool_store.py                  # PhysicalKVPool & KVPoolStore：本地 HBM/DRAM 池容量摸底、统一分配、按 ID 索引与销毁
```

- **无环依赖**：`kv_pool/` 仅依赖 `torch` 与 `ipc/wire_codec.py`，**不依赖** `attention/`、`models/`、`distributed/`、`worker/`；`attention/` 只消费 `PhysicalKVPool` 零拷贝视图，不再自行管理物理分配与主机共享内存；`worker/` 保持极薄顶层编排。

## 池创建归属与跨进程共享分发

```mermaid
flowchart TD
    P1["1. Worker probe_worker_spec()<br/>上报 HBM/DRAM LocalPoolSpec<br/>（含 available_blocks、bytes_per_block、tp_shared）"] --> B["2. C++ KVPoolBuilder::build()<br/>校验各共享 rank bytes_per_block 一致<br/>规划 SharedRegionSpec（纯逻辑，零系统调用）"]
    B --> M["3. IpcWorkerChannel::init_kv()<br/>SharedMemoryRegion::create() 建 memfd（可选 2MB/1GB HugeTLB）<br/>单次多线程并行预触页后经 SCM_RIGHTS 分发 fd"]
    M --> W["4. Worker KVPoolStore.allocate()<br/>HBM: torch.empty CUDA uint8（槽 0 清零作 sink）<br/>DRAM: fstatvfs 识页大小 + mmap + 对齐分块 cudaHostRegister（4 KiB 额外 mlock）"]
    W --> A["5. AttentionBackend.init_pool(hbm_pool)<br/>零拷贝 view_as() 绑定各层视图 → 回复 InitAck"]
```

- **为什么由 C++ `Engine` 创建 `memfd` 而非 Worker 建 `/dev/shm`**：
  - `memfd_create(..., MFD_CLOEXEC)` 不在 `/dev/shm` 留下任何文件路径，无论正常退出还是 `SIGKILL` 强杀，内核在最后一份映射释放后自动 100% 回收物理内存；
  - 随已有 `AF_UNIX` `socketpair` 的 `InitKV` 帧通过 `SCM_RIGHTS` 一次传完，**零跨进程 barrier**；
  - C++ `Engine` 依然保持**零 CUDA 依赖**，CUDA 钉页（`cudaHostRegister`）由持有各自 CUDA Context 的 Worker 进程完成。
- **按 `tp_shared` 与 `shard_size` 决定的跨 DP/TP/EP 共享粒度**（由 `KVPoolBuilder` 按同一公式统一规划，令 `stage_idx = dp * tp_size + tp`、`shard_size = 0` 默认取 `tp_size`）：
  - **`tp_shared = true`**（如 MLA / DSA，各 TP 副本 KV 相同）：HBM 按 DP 域独立、HostDRAM 全局创建 **1 份** `memfd` 供全机所有 DP × TP rank 共同映射（写回由 `KvTransferPlanner` 限定仅 `tp_rank == 0` 单写者）；
  - **`tp_shared = false`（按 `shard_size` 统一泛化）**：每个 `DeviceHBM` 池按 `(stage_idx / shard_size, pp, cp)` 合并为 1 个全局池（`PoolMeta` 覆盖 `W = shard_size / tp_size` 个连续 DP 域）：常规 MHA/GQA 与未跨 DP 的 KDA 取 `shard_size = tp_size`（`W = 1`，每 DP 独立）；KDA 独立并行（[kda-over-ep.md](kda-over-ep.md)）取 `shard_size = kda_tp_size`（`W = kda_tp_size / tp_size`，同 KDA-TP 组共享 1 个全局 HBM 池）；HostDRAM 统一按 `stage_idx % shard_size` 创建 `shard_size` 份 `memfd` 跨组共享。
- **混合模型 HBM 池配额（LinearState + Paged KV）**：由 [ServerArgs](../config/server-args.md) 的 `engine.linear_state_slots`（默认 `0` 自动）与 `engine.linear_state_memory_fraction`（默认 `0.25`）控制：
  - `linear_state_slots > 0`：显式分配精确线性状态槽位数，显存不足直接 fail-fast；
  - `linear_state_slots == 0` 且关闭快照（`kda_checkpoint_interval == 0`）：仅分配工作槽（`W * max_batch_size`，其中 `W = shard_size / tp_size`），其余显存全归页式 KV 池；
  - `linear_state_slots == 0` 且开启快照：在可用 KV HBM 内按 `linear_state_memory_fraction` 切分线性状态池，下限保底 `W * max_batch_size + 1`（满足满并发与轮转余量），其余全归页式 KV 池。
- **DRAM 容量、HugeTLB 大页与多线程预触页**：
  - 容量由 [ServerArgs](../config/server-args.md) 的 `engine.dram_kv_gb`（**整机共享 DRAM 总预算**，单块整机字节统一按 `(tp_shared ? 1 : shard_size) * pp_size * cp_size` 折算，多 DP 共享不重复计费）/ `engine.dram_kv_blocks` 控制（默认均为 `0` 不创建 DRAM 池）；大页策略由 `engine.dram_kv_hugepage_size` 控制（枚举 `none` / `2MB` / `1GB`，默认 `none` 走常规 4 KiB 页）；当 `LocalPoolSpec::bytes_per_block == 0` 时（如纯控制面 mock 测试），`IpcWorkerChannel` 跳过 `memfd` 创建，保持零开销兼容；
  - **2MB / 1GB HugeTLB 与对齐**：Linux 下开启大页时，`SharedMemoryRegion::create()` 使用 `MFD_CLOEXEC | MFD_HUGETLB | MFD_HUGE_2MB`（或 `MFD_HUGE_1GB`）并将 `ftruncate` 长度向上对齐到大页整数倍；Python Worker 无需额外 IPC 协议字段，直接通过 `os.fstatvfs(fd).f_bsize` 自动识别底层页大小，按 `mapped_bytes = round_up(num_bytes, backing_page_size)` 做 `mmap` 及分块 `cudaHostRegister`（每段起止及尾段长度均对齐 `lcm(backing_page_size, page_bytes_per_layer)`，满足 CUDA 驱动大页对齐约束），对外暴露精确逻辑切片 `[:num_bytes]`；
  - **C++ 父进程单次多线程预触页**：`SharedMemoryRegion::create()` 在分发 `fd` 前临时 `mmap(MAP_SHARED)` 并按底层页边界切分多线程并行预触页，随后 `munmap` 父进程映射；4 KiB 常规页走 `madvise(MADV_POPULATE_WRITE)`（内存不足时安全返回 `ENOMEM`），HugeTLB 在 `mmap(MAP_SHARED)` 阶段已由内核完成大页预留（不足直接 `ENOMEM` 失败），多线程按大页步长直接写触页规避 `madvise` 在 `hugetlbfs` 上的内核锁串行化；各 Worker 不再重复全量预触页，只需并发完成 `cudaHostRegister`；
  - **HugeTLB 跳过冗余 `mlock`**：Linux HugeTLB 页天然常驻且不可换出，仅在 `backing_page_size <= mmap.PAGESIZE`（4 KiB 常规页）时调用 `mlock` / `munlock`。

## 统一 `Layer-First` 同构字节池布局

`KVPoolStore` 按 `local_pool_id` 统一管理本卡所有物理池，**GPU HBM 与 Host DRAM 保持完全同构的 `Layer-First` 连续 `uint8` 布局**：

| 池层级 | 底层存储 | `PhysicalKVPool.data` 形状 (`uint8`) | `page_offset` | 槽 0 语义 |
| --- | --- | --- | --- | --- |
| **`DeviceHBM`** | CUDA 显存 Tensor | `[num_layers, num_blocks + 1, page_bytes_per_layer]` | `1`（`PageId p → p + 1`） | 永久清零作 padding sink（Dummy / CUDA Graph 安全写） |
| **`HostDRAM`** | `SharedPinnedBuffer`（`mmap` + 对齐分块 `cudaHostRegister`，4 KiB 页额外 `mlock`） | `[num_layers, num_blocks, page_bytes_per_layer]` | `0`（`PageId p → p`） | 无 padding sink，全部 `num_blocks` 槽均为有效数据页 |

- **为什么统一 `Layer-First`（且单层单页字节连续）**：
  1. **算子与局部性友好**：第 `l` 层的 `data[l]` 是一段连续地址，单层计算只访问本层块区间，L2 / TLB 局部性最好；对 `FullAttnBackend` 而言，`view_as(dtype, (2, page_size, num_kv_heads, head_dim))` 得到的单层形状 `(num_blocks + 1, 2, page_size, num_kv_heads, head_dim)` 把同一页的 K/V 紧密打包，对齐 FlashInfer 标准布局且兼容 FlashAttention / Triton / Eager SDPA；
  2. **原生支撑逐层异步重叠（Per-Layer Overlap）**：H2D 升迁可按层 `l = 0..L-1` 依次拷入并记录 per-layer CUDA Event，前向算到第 `l` 层时 GPU 侧等待第 `l` 层 Event，实现后层 H2D 与前层计算完全重叠；
  3. **HBM 与 DRAM 零转置同构**：无需 GPU staging 转置缓冲，全架构（Full / SWA / MLA / KDA 及通过 `engine.kv_cache_dtype` / `engine.indexer_kv_dtype` / `engine.linear_state_dtype` / `engine.draft_kv_cache_dtype` 开启的 `FP8_E4M3` / `FP8_DS_MLA` / `MXFP4` / KDA `BF16` / Draft SWA `FP8_E4M3`）均以统一字节页槽表达。

## HBM ↔ 共享 Host DRAM 批量 DMA 搬运与 `laoyaoOps` 演进

- 本层只负责物理池创建、视图暴露与资源释放，搬运执行由独立轻量模块 `python/laoyao_infer/kernels/kv_copy.py` 承载（未来 `laoyaoOps` 提供对应 AOT 算子后直接替换并移除）。
- **`copy_kv_pages()` 0-SM 批量拷贝**：将同向离散页对按 `(src_pool, dst_pool)` 分组合并连续页段，单次调用 CUDA 13 驱动原语 `cuMemcpyBatchAsync_v2` 提交全部层或指定单层 `layer_idx` 的 Copy Engine DMA 传输（均开启 `CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE`；D2H 使用 `CU_MEMCPY_SRC_ACCESS_ORDER_STREAM` 确保先写后读，H2D 使用 `CU_MEMCPY_SRC_ACCESS_ORDER_ANY` 允许驱动免流序串行化直读已落盘的 Host 钉页）。
- **双流全双工与跨步非阻塞执行**（由高内聚模块 `python/laoyao_infer/worker/local_transfer_executor.py` 承载）：
  - **双流分离**：独立持有 `_h2d_stream`（Promote）与 `_d2h_stream`（Demote），充分利用 PCIe 全双工带宽，避免长 D2H 队头阻塞新请求的 H2D；发射前先在计算流打点 `_ev_before_xfer` 并令对应搬运流 `wait_event`（防止 H2D 覆写前序在途读页、保证 D2H 读到前序已写完热页）；
  - **Promote（H2D：DRAM → HBM）逐层重叠**：按模型前向扫描得到的交错层序表 `layer_order`（Target 各层按前向序，Speculator 后端层排末尾，如 Kimi K3.1 Pro 的 3 KDA + 1 MLA 交替后再接 Draft SWA）逐层提交 `copy_kv_pages(..., layer_idx=...)`，Target 每层末尾记录 `layer_ready_events[(local_group_id, local_layer_idx)]` 透传给 `ForwardContext`，各 Attention 层在 QKV 投影后、读 KV/State 前执行 1 行 GPU 侧 `wait_event`（无 Promote 时零开销）；整批 H2D 尾端从复用事件池记录 1 个 `h2d_done_event` 一物三用——既用于 Full CUDA Graph `replay()` 前等、又用于 Speculator 运行前等（Draft SWA H2D 全被 Target 计算隐藏）、还直接入队 `_pending_h2d` 供步尾 `event.query()` 确认落盘；
  - **跨步非阻塞回执（零 `synchronize` / 零 `barrier`）**：每批 H2D / D2H 提交后均将复用事件池的流尾 `cudaEvent` 挂入 `_pending_h2d` / `_pending_d2h` FIFO。活跃计算步（`Prefill` / `Decode` / `Dummy`）结束时仅对队首做纳秒级非阻塞 `event.query()` 弹出已落盘批次，仅在空闲收尾 `Cleanup` 中对双流执行 `synchronize()` 刷空残留批次；回包遵循统一规则——需要汇报计算步的 `output_rank` 顺路搭车 `WorkerOutput(step_id=plan.step_id, ...)`，其余情况只要有完成项即单向异步发送 `WorkerOutput(step_id=None, items=[], completed_transfers=...)`，由 C++ `StepResultCollector` 按 `(transfer_id, remaining_ranks)` 归零收齐。

## Fail-Fast 与生命周期清理

- **禁止静默降级**：配置 HugeTLB 时若 `memfd_create` / `ftruncate` / `mmap` 大页预留或预触页失败（如宿主机未预留足够大页），立即抛异常终止初始化，**绝不静默回退到 4 KiB 常规页**；Worker 侧 `mmap`、对齐分块 `cudaHostRegister` 或 `mlock` 任一步失败同样立即逆序回滚并抛异常，**绝不静默回退为 pageable 拷贝**。
- **确定性释放**：`ModelRunner.close()` → `KVPoolStore.close()` → `SharedPinnedBuffer.close()` 在 `worker_main.py` 退出 `finally` 中严格按逆序执行 `munlock`（若曾 `mlock`）→ `cudaHostUnregister` → `mmap.close()` → `os.close(fd)`；父进程在全部 Worker 回复 `InitAck` 后即可关闭自身持有的 `memfd` 副本。

[SharedMemoryRegion](../../../csrc/engine/worker_channel/shared_memory_region.h) · [SharedPinnedBuffer](../../../python/laoyao_infer/kv_pool/host_memory.py) · [KVPoolStore](../../../python/laoyao_infer/kv_pool/pool_store.py) · [Python GPU Worker 总览](gpu-worker.md) · [Attention 与显存池自治](attention-cache.md) · [Engine 总览](../engine/engine.md) · [执行计划与通道协议](../engine/execution-plan.md) · [ServerArgs](../config/server-args.md)
