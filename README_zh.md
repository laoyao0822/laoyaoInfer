# laoyaoInfer

[English](README.md) | [中文](README_zh.md)

**laoyaoInfer** 是一个基于 **单进程 C++20 控制面 + 极薄 Python GPU Worker** 架构的高性能大模型推理引擎。项目从第一性原理出发，面向超大规模混合注意力 MoE、长上下文分层 KV 缓存与异构 PD 分离部署，保持控制面与执行面边界清晰、模块高内聚低耦合、无冗余抽象。

---

## 核心优势

- **单共享域唯一 C++20 控制进程**  
  同一共享域（同机 / 同 NVLink-EP-DRAM 域内全部 `DP × CP × TP × PP` GPU）仅启动 1 个原生 C++20 控制进程（`InstanceRuntime`），统一持有全局唯一的 `Scheduler`、`KVManager`、`Engine`、`TransferManager` 与 `InstanceMonitor`。彻底消除多 DP 拆分 N 套 Python 调度器导致的前缀缓存割裂，原生支撑 EP 锁步与整机共享 DRAM 池化。
- **混合注意力与线性状态一等公民**  
  同一套 `KVManager` 与链式 SHA-256（含多模态 `mm-hash`）`PrefixManager` 统一管理 Full MLA KV、Sparse Indexer K、滑动窗口（SWA）与线性递归状态（KDA），涵盖前缀快照顺路导出、Decode 双槽 COW 轮转，并支持独立 `kda_tp_size` 并行以消除多 DP/EP 场景下的线性注意力权重与状态冗余。
- **L1/L2 统一池化与 HiSparse 分层稀疏卸载**  
  卡内 HBM（L1）与经 `memfd + SCM_RIGHTS` 整机共享的 Pinned HostDRAM（L2）统一纳入同一 `KVAllocator` 与水位驱逐闭环，由 0-SM `cuMemcpyBatchAsync` 异步执行跨步 Demote 与逐层 H2D Promote。开启 **HiSparse** 后，MLA KV 直接以 NUMA-local HostDRAM 为主池，Indexer K 驻留 HBM，KDA/SWA 独占 L2 HostDRAM 缓冲；GPU 侧 3 页环形 Active Tail 与 Token 级 LRU Hot Cache 全程兼容 Full CUDA Graph。
- **极简对称 Pull 跨实例传输与异构拓扑直连**  
  跨实例搬运（P→D 交接、P→P 前缀复用、D→P 多轮回传）仅靠 3 个 gRPC 控制 RPC 联动 `PromptLast` / `PrefixPin` / `PendingKV` 租约，控制面触发与物理 `RDMA READ/WRITE`（NIXL UCX）解耦，对 `model.forward()` 零侵入；原生支持 **PCP（`cp_size > 1` 条带 HBM）↔ Decode（`dp_size > 1` HiSparse HostDRAM + L2）** 双向零 rank-0 汇聚并行直传。

---

## 系统架构

```mermaid
flowchart TB
    GW["Gateway / gRPC 客户端"] --> RS["RequestServer 与 RequestIO"]

    subgraph CP["单实例 C++20 控制进程 (InstanceRuntime)"]
        direction TB
        RS --> SCH["Scheduler 与 DpRouter\n(Continuous Batching / InFlightSteps)"]
        SCH <--> KVM["KVManager\n(PrefixManager · KVAllocator · Migrator)"]
        SCH --> ENG["Engine 与 StepPlanPipeline\n(CP · KvDelta · KvTransfer · CudaGraph · EpMeta)"]
        KVM -. "只读块表" .-> ENG
        KVM <--> XFER["TransferManager\n(对称 Pull gRPC + TransferPlanner)"]
        SCH <--> XFER
        MON["InstanceMonitor\n(热负载 LoadSnapshot / Prometheus HTTP)"]
        SCH -. "旁路采集" .-> MON
        KVM -. "旁路采集" .-> MON
        ENG -. "旁路采集" .-> MON
    end

    ENG <== "Unix Socket IPC (ExecutionPlan / WorkerOutput)\n+ memfd / SCM_RIGHTS 整机共享 HostDRAM" ==> WK
    XFER -. "每 Rank 独立异步传输通道" .-> TW

    subgraph WK["N × Python GPU Worker (每卡 1 进程)"]
        direction LR
        MR["ModelRunner 与 RequestSlots\n(Full CUDA Graph / 投机解码)"]
        POOL["PhysicalKVPool\n(Layer-First HBM + 共享 DRAM + HiSparse Slab)"]
        ATTN["Attention 与多模态\n(KDA · MLA/DSA · SWA · Vision Encoder)"]
        TW["TransferWorkerLoop\n(NIXL UCX RDMA)"]
        MR --- POOL
        MR --- ATTN
    end

    WK --> OPS["独立算子库 (laoyaoOps / CUDA / NCCL)"]
```

### 控制面与执行面职责边界

| 层级 | 模块 | 核心职责 |
| --- | --- | --- |
| **控制面 (C++20)** | `InstanceRuntime` | 模块装配、多源粘性唤醒事件循环（固定顺序：`Engine 收口 → Transfer 结算 → Scheduler 排班`）与信号优雅停机。 |
| **控制面 (C++20)** | `Scheduler` / `DpRouter` | 全局请求状态机、Chunked Prefill 与 Continuous Batching、多 DP 负载均衡（前缀亲和 / 最小负载 / 轮询，带虚拟负载防惊群）与有界多步重叠；不感知物理页号与硬件细节。 |
| **控制面 (C++20)** | `KVManager` | 统一前缀索引（链式 SHA-256 + `mm-hash`）、多池多层级 `KVAllocator`、L1↔L2 水位 `Migrator` 与 RAII 租约管理；拓扑无关。 |
| **控制面 (C++20)** | `Engine` / `StepPlanPipeline` | 启动两阶段 KV 布局握手；每步将逻辑 `StepPlan` 翻译为 per-rank 增量 `ExecutionPlan`（CP 切分、块表差量、L2 搬运、CUDA Graph bucket、EP 锁步/Dummy 元数据）；不碰权重与 CUDA。 |
| **控制面 (C++20)** | `TransferManager` | 跨实例导出与拉取协调、拓扑感知 `TransferPlanner` 切片合并与 `IpcTransportBackend` 异步下发。 |
| **控制面 (C++20)** | `InstanceMonitor` | 旁路无阻塞采集，分离供路由读取的热 `LoadSnapshot` 与 HTTP `/metrics`、`/health` 暴露。 |
| **执行面 (Python)** | GPU Worker (`ModelRunner`) | 权重加载、`Layer-First` HBM 与共享 DRAM 物理池分配、块表增量同步、前向计算、Full CUDA Graph 捕获回放、采样及后台 RDMA 执行。 |

---

## 核心设计精要

1. **统一请求生命周期与“上界预留 + GPU 自治”异步重叠**  
   Prefill、Decode、Hybrid 三种角色复用同一请求状态机（`WAITING → READY → PROMPT → PROMPT_LAST → DECODE → DECODE_LAST → FINISHED`）。在多步在途重叠与变长投机解码（`Q = 1 + K`）期间，控制面按最坏上界备齐页与状态槽、不阻塞等上步 GPU 回包；Worker 在已分配边界内由 GPU 自主维护真实进度与推进，待 `StepResult` 返回后控制面按实结账。  
   → [scheduler-step.md](docs/design/scheduler/scheduler-step.md) · [mtp.md](docs/design/worker/mtp.md)

2. **三大 RAII 租约驱动的零拷贝 KV 治理**  
   - `PrefixPin`：已发布前缀页的共享只读租约（本地前缀命中与远端前缀导出共用）。  
   - `PendingKV`：异步/并发生产去重租约（同段仅 `produces=true` 分配目标页，其余等待方自动搭便车），支持原子 OOM 回滚与级联失败撤销。  
   - `MigrationLease`：本地 L1↔L2 原地迁址租约（H2D Promote / D2H Demote），异常或取消自动 RAII 退页。  
   → [kv-cache.md](docs/design/kv_manager/kv-cache.md) · [pending-kv.md](docs/design/kv_manager/pending-kv.md) · [migration-lease.md](docs/design/kv_manager/migration-lease.md)

3. **三阶段可插拔 `StepPlanPipeline`**  
   每步执行计划按固定三阶段顺序编排：`Topology`（`CpPlanner`）→ `Resource`（`KvDeltaPlanner`、`KvTransferPlanner`）→ `ExecutionMeta`（`CudaGraphPlanner`、`EpMetaPlanner`）。各 Planner 按特性开关按需挂载，未开启功能零开销，避免单一大类膨胀。  
   → [step-plan-pipeline.md](docs/design/engine/step-plan-pipeline.md)

4. **控制面定 Bucket 的 Full CUDA Graph**  
   Decode 批大小的 Graph bucket 匹配与多卡 DP/EP 锁步对齐在控制面提前完成；Worker 将元数据与激活缓冲分域静态化，仅通过 3 个极简 `AttentionBackend` 钩子接入，并按降序捕获复用显存池。  
   → [cuda-graph.md](docs/design/worker/cuda-graph.md) · [cuda-graph-planner.md](docs/design/engine/cuda-graph-planner.md)

5. **对称 Pull 跨实例传输与异构拓扑页映射**  
   `TransferManager` 通过 3 个 gRPC RPC（`GetPeerInfo`、`AcquireSource`、`ReleaseSource`）与 `PromptLast` 两阶段保页统一处理 P→D / P→P / D→P。`TransferPlanner` 基于连续 `Layer-First` 物理字节池完成连续页合并与跨拓扑切片映射，支持异构 `num_blocks`、HBM↔DRAM 跨层、分片 KDA 状态及双向 `PCP (CP > 1) ↔ DP (CP = 1, HiSparse + L2)` 并行直传。  
   → [kv-transfer.md](docs/design/kv_transfer/kv-transfer.md) · [pcp.md](docs/design/worker/pcp.md) · [hisparse.md](docs/design/worker/hisparse.md)

6. **前缀感知的多模态推理**  
   多模态输入（`MultimodalItem`）经 `mm-hash` 区间混入块级前缀哈希，前缀命中时自动跳过冗余视觉编码；仅对未命中项按需执行视觉前向（配 GPU Embedding Cache 与 `PCP` 协同）并直接拼接进文本隐态。  
   → [multimodal.md](docs/design/worker/multimodal.md)

---

## 主要功能矩阵

| 维度 | 已实现能力 |
| --- | --- |
| **模型与注意力** | 混合线性 + 稀疏注意力 MoE（KDA + NoPE MLA/DSA + Latent MXFP4 MoE + Block AttnRes）、多步投机解码（MTP）、视觉多模态推理流水线。 |
| **并行与调度** | `TP`、`DP`（前缀亲和 / 最小负载 / 轮询防惊群）、`EP`（含跨 EP 切分 Shared Experts、双流 Token-AG/Weight-AG 重叠与 MNNVL 集合通信）、`CP` / Prefill 上下文并行（`PCP` 页级条带 KV 池）、独立 `kda_tp_size`、Chunked Prefill、Continuous Batching、多步异步重叠。 |
| **KV Cache 与精度** | 链式 SHA-256 + `mm-hash` 混合前缀缓存、整机共享 L2 Pinned HostDRAM 动态池化（`memfd` + 可选大页）、水位驱动 0-SM 异步 Demote/Promote（`cuMemcpyBatchAsync`）、HiSparse 分层稀疏 MLA 卸载（NUMA-local HostDRAM + Active Tail + Token 级 LRU Hot Cache）、细粒度缓存精度（MLA `fp8_ds_mla`、Indexer `mxfp4`、线性状态 `bf16`、Draft SWA `bf16`/`fp8`）。 |
| **PD 分离传输** | P→D / P→P / D→P 统一对称 Pull、NIXL UCX 后端（`RDMA READ` 与 `RDMA WRITE`）、异构 `PCP ↔ DP+HiSparse+L2` 双向直传。 |
| **运行、采样与观测** | Full CUDA Graph（多桶降序捕获、EP/DP 锁步）、无状态 `(seed, pos)` 四档采样（Greedy / Top-K / Top-P / Min-P）、CLI/YAML/ENV 分组配置与 fail-fast 校验、Prometheus `/metrics` 与 `/health`。 |

---

## 快速开始

### 环境依赖

- **C++20 控制面**：CMake `>= 3.20`、C++20 编译器、`gRPC`、`Protobuf`、`yaml-cpp`、`OpenSSL (Crypto)`
- **Python GPU Worker**：Python `>= 3.10`、PyTorch（CUDA）、`laoyaoOps` 算子库；启用跨实例 RDMA 时需安装 `nixl`

### 编译与测试

```bash
# 编译 C++ 控制面主程序与全部测试目标
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 运行全量 C++ 单元与控制面集成测试
ctest --test-dir build --output-on-failure

# 运行 Python GPU Worker 单元测试（需具备 GPU 与 PYTHONPATH）
PYTHONPATH=python pytest tests/worker/
```

### 典型部署示例

#### 1. PD 分离 Prefill 实例（`PCP8` + NIXL）

```bash
./build/laoyao-infer \
  --listen=0.0.0.0:50051 \
  --monitor_address=0.0.0.0:9091 \
  --enable_metrics=true \
  --role=prefill \
  --dp_size=1 --tp_size=1 --cp_size=8 --ep_size=8 --kda_tp_size=8 \
  --model_path=/path/to/model_dir \
  --speculative_model_path=/path/to/draft_model_dir \
  --num_speculative_tokens=7 \
  --page_size=64 \
  --max_model_len=32768 \
  --max_batch_tokens=8192 \
  --chunked_prefill_size=8192 \
  --kv_cache_dtype=fp8_ds_mla \
  --indexer_kv_dtype=mxfp4 \
  --linear_state_dtype=bf16 \
  --draft_kv_cache_dtype=bf16 \
  --kv_transfer_backend=nixl \
  --kv_transfer_direction=read \
  --kv_transfer_advertise_address=<prefill_host>:50051
```

#### 2. PD 分离 Decode 实例（`DP8 + EP8 + KDA-TP8` + HiSparse + Full CUDA Graph + NIXL）

```bash
./build/laoyao-infer \
  --listen=0.0.0.0:50052 \
  --monitor_address=0.0.0.0:9092 \
  --enable_metrics=true \
  --role=decode \
  --dp_size=8 --tp_size=1 --ep_size=8 --kda_tp_size=8 \
  --model_path=/path/to/model_dir \
  --speculative_model_path=/path/to/draft_model_dir \
  --num_speculative_tokens=7 \
  --page_size=64 \
  --max_model_len=32768 \
  --gpu_memory_utilization=0.90 \
  --enable_hisparse=true \
  --hisparse_host_pool_gb=32 \
  --hisparse_hot_tokens_per_req=18432 \
  --enable_cuda_graph=true \
  --cuda_graph_capture_sizes='[1,2,4,8]' \
  --kv_cache_dtype=fp8_ds_mla \
  --indexer_kv_dtype=mxfp4 \
  --linear_state_dtype=bf16 \
  --draft_kv_cache_dtype=bf16 \
  --kv_transfer_backend=nixl \
  --kv_transfer_direction=read \
  --kv_transfer_advertise_address=<decode_host>:50052
```

完整 CLI/YAML 配置与兼容性校验规则详见 [server-args.md](docs/design/config/server-args.md)。

---

## 仓库结构与设计文档

```text
laoyaoInfer/
├── csrc/                        # C++20 控制面（~16.6K LOC）
│   ├── config/                  # 分组 ServerArgs（CLI / YAML / ENV）与 fail-fast 校验
│   ├── runtime/                 # InstanceRuntime 模块装配与粘性唤醒主循环
│   ├── scheduler/               # Scheduler、RequestIO/gRPC 服务、DpRouter、InFlightSteps
│   ├── kv_manager/              # KVManager、PrefixManager、KVAllocator、Migrator 与三大租约
│   ├── engine/                  # Engine、ParallelTopology、KVPoolBuilder、StepPlanPipeline、IPC
│   ├── kv_transfer/             # TransferManager、TransferPlanner、IpcTransportBackend
│   └── monitor/                 # InstanceMonitor 与 Prometheus HTTP 服务
├── python/laoyao_infer/         # Python GPU Worker（~14.5K LOC）
│   ├── worker/                  # ModelRunner、RequestSlots、CudaGraphRunner、HiSparse
│   ├── kv_pool/                 # Layer-First HBM / 共享 HostDRAM 物理池与 NUMA 绑核
│   ├── attention/               # 注意力后端（KDA、MLA/DSA、SWA、HiSparse）
│   ├── models/ & layers/        # 模型实现、MoE、合并投影与归一化层
│   ├── spec_decode/             # MTP 投机解码执行器与草稿缓存
│   ├── multimodal/              # 视觉编码、mm-hash 对齐与 GPU Embed Cache
│   ├── kv_transfer/             # Worker 侧 TransferWorkerLoop 与 NIXL UCX 传输后端
│   ├── weights/                 # 权重加载与初始化
│   └── distributed/ & ipc/      # ParallelState（TP/DP/CP/EP/KDA-TP）与二进制线协议
├── protocol/                    # Protobuf / gRPC 协议定义（推理与 KV 传输服务）
├── docs/design/                 # 30+ 篇模块化正式设计文档
└── tests/                       # C++ 控制面测试与 Python GPU Worker 单元测试
```

各模块完整设计细节请查阅 [设计文档总览](docs/design/README.md)。
