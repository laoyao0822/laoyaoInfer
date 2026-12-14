# Python GPU Worker 总览

> **这篇文档讲什么**：每张 GPU 上的 Python Worker 的模块分层、依赖边界，以及与 C++ `Engine` 配合的两阶段启动握手流程。  
> **核心设计**：C++ 控制面负责全局调度、前缀树与跨卡规划，Python Worker 保持极薄、无状态调度逻辑；统一包名 `python/laoyao_infer/`，除 `torch` 与 `safetensors` 外克制引入第三方依赖。

## 模块分层与无环边界

```text
python/laoyao_infer/
├── ipc/                 # [已有] wire_codec.py：与 C++ IpcWorkerChannel 字节对齐的二进制帧与 IpcSocket（含 SCM_RIGHTS 收 fd）
├── kv_pool/             # 物理 KV 池生命周期与共享内存管理：SharedPinnedBuffer / PhysicalKVPool / KVPoolStore
├── kernels/             # 轻量/临时框架内算子（零编译链，如 0-SM cuMemcpyBatchAsync_v2 批量页搬运；沉淀进 laoyaoOps 后移除）
├── distributed/         # NCCL 进程组（TP / PP / CP / EP）与集合通信原语
├── weights/             # safetensors 分片流式读取与按 TP/EP 切分（对应 coredesign #14 WeightManager）
├── attention/           # 按模型架构拆分的 Attention 后端：消费 kv_pool 零拷贝视图，自治块表/状态表与算子元数据
├── layers/              # 模型无关基础层（Linear / Norm / RoPE / Sampler / MoE），预留对接独立算子库 laoyaoOps
├── models/              # 模型注册与纯 PyTorch 模型前向（只调 layers/ 与 attention/）
└── worker/              # 顶层薄编排：worker_main / model_runner / local_transfer_executor / request_slots / forward_context / cuda_graph_runner
```

| 模块 | 职责边界 | 禁止侵入 |
| --- | --- | --- |
| **`ipc/`** | 二进制帧编解码与 `IpcSocket` 收发（含启动期 `SCM_RIGHTS` 收 `fd`） | 不碰 PyTorch、CUDA、模型 |
| **`kv_pool/`** | 统一 `Layer-First` HBM/DRAM 物理页池分配、`memfd` `mmap` 与 `cudaHostRegister` 生命周期管理 | 不碰 `attention/`、`models/`、`distributed/`、`worker/` |
| **`kernels/`** | 轻量/临时算子孵化区（仅纯 Triton 或 `ctypes` 调系统库，如 `kv_copy.py` 0-SM 批量 DMA 搬运） | 不放重计算核、不引入构建链、不留 fallback 双分支 |
| **`distributed/`** | TP/PP/CP/EP 通信组与集合原语 | 不碰 IPC、调度、块表 |
| **`weights/`** | 权重流式加载、量化读取与按并行度切分 | 不碰 IPC、KV 池、前向执行 |
| **`attention/`** | 按模型架构消费 `kv_pool/` 零拷贝视图，自治块表/状态表与算子元数据 | 不碰 IPC、共享内存，**不认 `request_id`**（只认 `req_slot` 与 `local_group_id`） |
| **`models/`** | 纯前向 `model(input_ids, positions)` | **零感知 IPC、调度、块表、CUDA Graph** |
| **`worker/`** | 顶层装配、两阶段握手、计划翻译与执行路由 | 不写具体模型公式或具体 Attention 块表布局 |

## 两阶段启动握手

与 C++ [KVPoolBuilder](../../../csrc/engine/topology/kv_pool_builder.h) 严格 1:1 配合（[Engine 总览](../engine/engine.md)）：

1. **阶段 1（`HandshakeProbe` 摸底）**：`worker_main` 绑卡并初始化 `distributed/` NCCL 组 → `ModelRunner` 通过 `models/` 建模型、`weights/` 加载并切分权重（`--load-format auto` 流式读取 safetensors；`--load-format dummy` 仅读 `config.json` 并在 GPU 确定性原地初始化浮点权重、Norm/KDA 稳定初值与合法 MXFP4 UE8M0 缩放因子，跳过大权重磁盘 IO 秒启真实算子） → 扫描各层 `AttentionLayerBase` 按架构归并创建 `attention/` 各组后端 → 在 `ForwardContext(is_profile=True)` 下跳过 KV 跑 1 次最大预算 dummy forward 测出剩余显存 → 按各后端 `bytes_per_block` 折算 `available_blocks` 上报 `WorkerSpec`（配置了 `dram_kv_gb` / `dram_kv_blocks` 时一并上报配对的 `HostDRAM` `LocalPoolSpec`）。
2. **阶段 2（`InitKV` → `InitAck` 分配与捕获）**：通过 `IpcSocket.recv_frame_with_fds()` 收到 C++ 对齐后的 `KVInitPlan` 及可选共享内存 `fd` → 由 `kv_pool.KVPoolStore` 一次性完成本卡全部 HBM 池分配与共享 DRAM 池映射钉页（细节见 [GPU / 共享 DRAM 物理 KV 池](kv-pool.md)；仅 `decode + --kv-transfer-backend fake` 传递 `--zero-init-kv` 时一次性清零 HBM 池与 HiSparse GPU Slab 防 NaN）→ 逐组调用 `backend.init_pool(hbm_pool, ...)` 绑定零拷贝层视图与块表/状态表 → 若开启 CUDA Graph，在真实池上完成 warmup 与降序捕获 → 回复 `InitAck`。

## 子文档导航

- [GPU / 共享 DRAM 物理 KV 池](kv-pool.md)：`kv_pool/` 模块、`memfd` + `SCM_RIGHTS` 分发、`SharedPinnedBuffer` 与统一 `Layer-First` 字节池布局。
- [Attention 与显存自治](attention-cache.md)：按模型架构拆 `attention/`、槽 0 预留、零拷贝池视图、增量同步与共享前缀（含 KDA COW）。
- [Plan 翻译与同步执行](plan-execution.md)：`RequestSlots`、5 扁平张量、`ForwardContext`、执行模式与显式同步点。
- [采样参数与 GPU 采样执行](sampling.md)：`SamplingParams` 校验透传、槽位驻留、无状态 `(seed, pos)` 随机数与 `laoyaoOps` 四档采样。
- [CUDA Graph 设计](cuda-graph.md)：控制面定 bucket、两域静态缓冲分离、`AttentionBackend` 3 钩子与捕获演进。
- [Kimi K3.1 Pro 与 laoyaoOps 接入](kimi-k3.md)：SM103 AOT 算子映射、KDA/MLA+DSA 物理池打包、Latent MXFP4 MoE 与 Block AttnRes。
- [KDA 独立 TP 并行（KDA-over-DP/EP）](kda-over-ep.md)：显式 `parallel.kda_tp_size` 权重切分、统一 `shard_size` 全局共享状态池与全路径元数据全局化。
- [Prefill 上下文并行（PCP）](pcp.md)：`role = prefill` 的 Zigzag 切分、`KVManager` 拓扑无关条带池、`CpPlanner`、MLA+DSA 页级 AllGatherKV 与异构 `PCP8 → DP8` PD 分离。
- [HiSparse 分层稀疏 KV 卸载](hisparse.md)：`MLA_KV / INDEXER_K` 双缓存组拆分、NUMA-local `HostDRAM` 主池泛化、3 页环形 Active Tail + Token 级 LRU Hot Cache、Full Decode CUDA Graph 与异构 `PCP8 → DP8 HiSparse` PD 分离。
