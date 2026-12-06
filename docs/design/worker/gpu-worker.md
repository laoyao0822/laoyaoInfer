# Python GPU Worker 总览

> **这篇文档讲什么**：每张 GPU 上的 Python Worker 的模块分层、依赖边界，以及与 C++ `Engine` 配合的两阶段启动握手流程。  
> **核心设计**：C++ 控制面负责全局调度、前缀树与跨卡规划，Python Worker 保持极薄、无状态调度逻辑；统一包名 `python/laoyao_infer/`，除 `torch` 与 `safetensors` 外克制引入第三方依赖。

## 模块分层与无环边界

```text
python/laoyao_infer/
├── ipc/                 # [已有] wire_codec.py：与 C++ IpcWorkerChannel 字节对齐的二进制帧与 IpcSocket
├── distributed/         # NCCL 进程组（TP / PP / CP / EP）与集合通信原语
├── weights/             # safetensors 分片流式读取与按 TP/EP 切分（对应 coredesign #14 WeightManager）
├── attention/           # 按模型架构拆分的 Attention 后端：各自治理 GPU 池 + 块表/状态表 + 元数据
├── layers/              # 模型无关基础层（Linear / Norm / RoPE / Sampler / MoE），预留对接独立算子库 laoyaoOps
├── models/              # 模型注册与纯 PyTorch 模型前向（只调 layers/ 与 attention/）
└── worker/              # 顶层薄编排：worker_main / model_runner / request_slots / forward_context / cuda_graph_runner
```

| 模块 | 职责边界 | 禁止侵入 |
| --- | --- | --- |
| **`ipc/`** | 二进制帧编解码与 `IpcSocket` 收发 | 不碰 PyTorch、CUDA、模型 |
| **`distributed/`** | TP/PP/CP/EP 通信组与集合原语 | 不碰 IPC、调度、块表 |
| **`weights/`** | 权重流式加载、量化读取与按并行度切分 | 不碰 IPC、KV 池、前向执行 |
| **`attention/`** | 按模型架构自治 GPU KV/State 池、块表/状态表与算子 | 不碰 IPC，**不认 `request_id`**（只认 `req_slot` 与 `local_group_id`） |
| **`models/`** | 纯前向 `model(input_ids, positions)` | **零感知 IPC、调度、块表、CUDA Graph** |
| **`worker/`** | 顶层装配、两阶段握手、计划翻译与执行路由 | 不写具体模型公式或具体 Attention 块表布局 |

## 两阶段启动握手

与 C++ [KVPoolBuilder](../../../csrc/engine/topology/kv_pool_builder.h) 严格 1:1 配合（[Engine 总览](../engine/engine.md)）：

1. **阶段 1（`HandshakeProbe` 摸底）**：`worker_main` 绑卡并初始化 `distributed/` NCCL 组 → `ModelRunner` 通过 `models/` 建模型、`weights/` 加载并切分权重 → 扫描各层 `AttentionLayerBase` 按架构归并创建 `attention/` 各组后端 → 在 `ForwardContext(is_profile=True)` 下跳过 KV 跑 1 次最大预算 dummy forward 测出剩余显存 → 按各后端 `bytes_per_block` 折算 `available_blocks` 上报 `WorkerSpec`。
2. **阶段 2（`InitKV` → `InitAck` 分配与捕获）**：收到 C++ 对齐后的 `KVInitPlan` → 逐组调用 `backend.init_pool(num_blocks, page_size)` 分配真实 GPU KV/State 池与块表/状态表（开启 L2 时同机全部 Worker 共同 `mmap` 并 `cudaHostRegister` 同一份 `/dev/shm` 共享 DRAM 池，采用与 GPU 一致的 `layer_first` 布局以支持零重排 per-layer 传输）→ 若开启 CUDA Graph，在真实池上完成 warmup 与降序捕获 → 回复 `InitAck`。

## 子文档导航

- [Attention 与显存自治](attention-cache.md)：按模型架构拆 `attention/`、槽 0 预留、增量同步与共享前缀（含 KDA COW）。
- [Plan 翻译与同步执行](plan-execution.md)：`RequestSlots`、5 扁平张量、`ForwardContext`、执行模式与显式同步点。
- [CUDA Graph 设计](cuda-graph.md)：控制面定 bucket、两域静态缓冲分离、`AttentionBackend` 3 钩子与捕获演进。
