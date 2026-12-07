# GPU / 共享 DRAM 物理 KV 池

> **这篇文档讲什么**：GPU HBM 池与跨进程共享 Host DRAM 池的创建归属、C++ `memfd` + `SCM_RIGHTS` 分发机制、统一 `Layer-First` 同构字节池布局，以及与 `attention/`、`laoyaoOps` 的接口边界。  
> **核心设计**：GPU 池由各 Worker 进程在本地 CUDA Context 分配，共享 Host DRAM 池由 C++ `Engine` 父进程通过 `memfd_create` 统一创建并随 `InitKV` 经 `SCM_RIGHTS` 分发 `fd`，各 Worker 自行 `mmap` + `MADV_POPULATE_WRITE` + 分块 `cudaHostRegister` + `mlock`；所有池在 `python/laoyao_infer/kv_pool/` 下统一抽象为 `Layer-First` 连续 `uint8` 字节池，与上层 Attention 算子及未来 `laoyaoOps` 搬运算子彻底解耦。

## 模块分层与无环依赖

```text
csrc/engine/worker_channel/
└── shared_memory_region.{h,cpp}   # Linux memfd_create + ftruncate 的 RAII 封装（Engine 侧零 CUDA 依赖）

python/laoyao_infer/kv_pool/
├── __init__.py                    # 导出 SharedPinnedBuffer、PhysicalKVPool、KVPoolStore
├── host_memory.py                 # SharedPinnedBuffer：mmap + MADV_POPULATE_WRITE + cudaHostRegister + mlock
└── pool_store.py                  # PhysicalKVPool & KVPoolStore：本地 HBM/DRAM 池容量摸底、统一分配、按 ID 索引与销毁
```

- **无环依赖**：`kv_pool/` 仅依赖 `torch` 与 `ipc/wire_codec.py`，**不依赖** `attention/`、`models/`、`distributed/`、`worker/`；`attention/` 只消费 `PhysicalKVPool` 零拷贝视图，不再自行管理物理分配与主机共享内存；`worker/` 保持极薄顶层编排。

## 池创建归属与跨进程共享分发

```mermaid
flowchart TD
    P1["1. Worker probe_worker_spec()<br/>上报 HBM/DRAM LocalPoolSpec<br/>（含 available_blocks、bytes_per_block、tp_shared）"] --> B["2. C++ KVPoolBuilder::build()<br/>校验各共享 rank bytes_per_block 一致<br/>规划 SharedRegionSpec（纯逻辑，零系统调用）"]
    B --> M["3. IpcWorkerChannel::init_kv()<br/>SharedMemoryRegion::create() 调 memfd_create + ftruncate<br/>随 InitKV 经 AF_UNIX SCM_RIGHTS 分发 fd"]
    M --> W["4. Worker KVPoolStore.allocate()<br/>HBM: torch.empty CUDA uint8（槽 0 清零作 sink）<br/>DRAM: mmap + MADV_POPULATE_WRITE + cudaHostRegister + mlock"]
    W --> A["5. AttentionBackend.init_pool(hbm_pool)<br/>零拷贝 view_as() 绑定各层视图 → 回复 InitAck"]
```

- **为什么由 C++ `Engine` 创建 `memfd` 而非 Worker 建 `/dev/shm`**：
  - `memfd_create(..., MFD_CLOEXEC)` 不在 `/dev/shm` 留下任何文件路径，无论正常退出还是 `SIGKILL` 强杀，内核在最后一份映射释放后自动 100% 回收物理内存；
  - 随已有 `AF_UNIX` `socketpair` 的 `InitKV` 帧通过 `SCM_RIGHTS` 一次传完，**零跨进程 barrier**；
  - C++ `Engine` 依然保持**零 CUDA 依赖**，CUDA 钉页（`cudaHostRegister`）由持有各自 CUDA Context 的 Worker 进程完成。
- **按 `tp_shared` 决定的跨 DP/TP 共享粒度**（由 `KVPoolBuilder` 统一规划）：
  - **`tp_shared = true`**（如 MLA / DSA，各 TP 副本 KV 相同）：全局创建 **1 份** `memfd`，全机所有 DP × TP rank 共同映射（写回由 `KvTransferPlanner` 限定仅 `tp_rank == 0` 单写者）；
  - **`tp_shared = false`**（如 MHA / GQA，KV 按头切分给各 TP rank）：按 `tp_rank` 创建 **`tp_size` 份** `memfd`，同一 `tp_rank` 跨全部 DP 域共享（如 DP 0 与 DP 1 的 `tp_rank = 0` 共享第 0 份、两域的 `tp_rank = 1` 共享第 1 份，使分片模型同样具备跨 DP 复用能力）。
- **DRAM 容量配置与兼容**：由 [ServerArgs](../config/server-args.md) 的 `engine.dram_kv_gb` / `engine.dram_kv_blocks` 控制（默认均为 `0` 不创建 DRAM 池）；当 `LocalPoolSpec::bytes_per_block == 0` 时（如纯控制面 mock 测试），`IpcWorkerChannel` 跳过 `memfd` 创建，保持零开销兼容。

## 统一 `Layer-First` 同构字节池布局

`KVPoolStore` 按 `local_pool_id` 统一管理本卡所有物理池，**GPU HBM 与 Host DRAM 保持完全同构的 `Layer-First` 连续 `uint8` 布局**：

| 池层级 | 底层存储 | `PhysicalKVPool.data` 形状 (`uint8`) | `page_offset` | 槽 0 语义 |
| --- | --- | --- | --- | --- |
| **`DeviceHBM`** | CUDA 显存 Tensor | `[num_layers, num_blocks + 1, page_bytes_per_layer]` | `1`（`PageId p → p + 1`） | 永久清零作 padding sink（Dummy / CUDA Graph 安全写） |
| **`HostDRAM`** | `SharedPinnedBuffer`（`mmap` + `cudaHostRegister` + `mlock`） | `[num_layers, num_blocks, page_bytes_per_layer]` | `0`（`PageId p → p`） | 无 padding sink，全部 `num_blocks` 槽均为有效数据页 |

- **为什么统一 `Layer-First`（且单层单页字节连续）**：
  1. **算子与局部性友好**：第 `l` 层的 `data[l]` 是一段连续地址，单层计算只访问本层块区间，L2 / TLB 局部性最好；对 `FullAttnBackend` 而言，`view_as(dtype, (2, page_size, num_kv_heads, head_dim))` 得到的单层形状 `(num_blocks + 1, 2, page_size, num_kv_heads, head_dim)` 把同一页的 K/V 紧密打包，对齐 FlashInfer 标准布局且兼容 FlashAttention / Triton / Eager SDPA；
  2. **原生支撑逐层异步重叠（Per-Layer Overlap）**：H2D 升迁可按层 `l = 0..L-1` 依次拷入并记录 per-layer CUDA Event，前向算到第 `l` 层时 GPU 侧等待第 `l` 层 Event，实现后层 H2D 与前层计算完全重叠；
  3. **HBM 与 DRAM 零转置同构**：无需 GPU staging 转置缓冲，全架构（Full / SWA / MLA / KDA 及 `laoyaoOps` 打包量化格式 `FP8_DS_MLA`、`MXFP4`）均以统一字节页槽表达。

## 与 `laoyaoOps` 搬运算子的边界预留

本层**只负责物理池创建、视图暴露与资源释放，不内置搬运算子实现**；后续接入 D2H / H2D 数据面时，直接将 `PhysicalKVPool.data`（`uint8`）与页号索引（含 `page_offset` 偏移）喂给独立算子库 `laoyaoOps` 提供的模型无关批量搬运原语（单层 `transfer_kv_layer` / 全层 `transfer_kv_all_layers`，底层按尺寸走 `cuMemcpyBatchAsync` 或 CuTe/Triton UVA kernel）。

## Fail-Fast 与生命周期清理

- **禁止静默降级**：`memfd_create` / `ftruncate`、`mmap`、分块 `cudaHostRegister`（按大块且对齐 OS 页与 `page_bytes_per_layer` 边界，防止驱动批量拷贝跨注册段）或 `mlock` 任一步失败，立即逆序回滚已分配资源并抛异常终止初始化，**绝不静默回退为 pageable 拷贝**。
- **确定性释放**：`ModelRunner.close()` → `KVPoolStore.close()` → `SharedPinnedBuffer.close()` 在 `worker_main.py` 退出 `finally` 中严格按逆序执行 `munlock` → `cudaHostUnregister` → `mmap.close()` → `os.close(fd)`；父进程在全部 Worker 回复 `InitAck` 后即可关闭自身持有的 `memfd` 副本。

[SharedMemoryRegion](../../../csrc/engine/worker_channel/shared_memory_region.h) · [SharedPinnedBuffer](../../../python/laoyao_infer/kv_pool/host_memory.py) · [KVPoolStore](../../../python/laoyao_infer/kv_pool/pool_store.py) · [Python GPU Worker 总览](gpu-worker.md) · [Attention 与显存池自治](attention-cache.md) · [Engine 总览](../engine/engine.md) · [执行计划与通道协议](../engine/execution-plan.md) · [ServerArgs](../config/server-args.md)
