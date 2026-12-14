# laoyaoInfer

[English](README.md) | [中文](README_zh.md)

**laoyaoInfer** is a high-performance LLM inference engine built around a **single-process C++20 control plane** and **thin Python GPU workers**. Designed from first principles for large-scale hybrid-attention MoE architectures, long-context tiered KV caching, and disaggregated Prefill/Decode (PD) serving, it keeps every subsystem cohesive, composable, and cleanly separated between control and execution.

---

## Core Advantages

- **Single Global C++20 Control Plane per Shared Domain**  
  One native C++20 control process (`InstanceRuntime`) owns the sole `Scheduler`, `KVManager`, `Engine`, `TransferManager`, and `InstanceMonitor` across all `DP × CP × TP × PP` GPUs in a shared NVLink/DRAM domain. This eliminates N-way prefix-cache fragmentation, simplifies EP lockstep coordination, and enables true host-wide shared DRAM pooling.
- **Hybrid Attention & Linear State as First-Class Citizens**  
  A unified `KVManager` and chained SHA-256 (+ multimodal `mm-hash`) `PrefixManager` govern Full MLA KV, Sparse Indexer K, Sliding-Window Attention (SWA), and Linear/Recurrent State (KDA) under one abstraction—including on-the-fly prefix snapshot export, dual-slot COW rotation during Decode, and independent `kda_tp_size` parallelism across DP/EP domains.
- **Pooled L1/L2 Memory & HiSparse Long-Context Offloading**  
  Device HBM (L1) and host-wide pinned DRAM shared via `memfd + SCM_RIGHTS` (L2) live inside the same `KVAllocator` and watermark eviction loop, moved asynchronously via 0-SM `cuMemcpyBatchAsync`. With **HiSparse**, MLA KV resides directly in NUMA-local HostDRAM primary pools while Indexer K stays in HBM and KDA/SWA utilize dedicated L2 HostDRAM buffers; GPU-side ring Active Tail + token-level LRU Hot Cache stay 100% compatible with Full CUDA Graph.
- **Lightweight Symmetric Pull KV Transfer & Heterogeneous PD Topologies**  
  Cross-instance KV movement (P→D handoff, P→P prefix reuse, D→P multi-turn prefix pull) uses 3 gRPC control RPCs bound to `PromptLast` / `PrefixPin` / `PendingKV` leases, decoupling control-plane pull initiation from physical `RDMA READ/WRITE` (NIXL UCX) with zero intrusion into `model.forward()`. Native direct page mapping supports heterogeneous topologies such as **PCP (`cp_size > 1`, page-striped HBM) ↔ Decode (`dp_size > 1`, HiSparse HostDRAM + L2)** with zero rank-0 gather bottlenecks.

---

## Architecture

```mermaid
flowchart TB
    GW["Gateway / gRPC Client"] --> RS["RequestServer & RequestIO"]

    subgraph CP["Single C++20 Control Process (InstanceRuntime)"]
        direction TB
        RS --> SCH["Scheduler & DpRouter\n(Continuous Batching / InFlightSteps)"]
        SCH <--> KVM["KVManager\n(PrefixManager · KVAllocator · Migrator)"]
        SCH --> ENG["Engine & StepPlanPipeline\n(CP · KvDelta · KvTransfer · CudaGraph · EpMeta)"]
        KVM -. "Read-only Block Tables" .-> ENG
        KVM <--> XFER["TransferManager\n(Symmetric Pull gRPC + TransferPlanner)"]
        SCH <--> XFER
        MON["InstanceMonitor\n(Hot LoadSnapshot / Prometheus HTTP)"]
        SCH -. "Bypass Metrics" .-> MON
        KVM -. "Bypass Metrics" .-> MON
        ENG -. "Bypass Metrics" .-> MON
    end

    ENG <== "Unix Socket IPC (ExecutionPlan / WorkerOutput)\n+ memfd / SCM_RIGHTS Shared HostDRAM" ==> WK
    XFER -. "Per-rank Async Transfer Socket" .-> TW

    subgraph WK["N × Python GPU Workers (1 Process per GPU)"]
        direction LR
        MR["ModelRunner & RequestSlots\n(Full CUDA Graph / Speculative Decoding)"]
        POOL["PhysicalKVPool\n(Layer-First HBM + Shared DRAM + HiSparse Slab)"]
        ATTN["Attention & Multimodal\n(KDA · MLA/DSA · SWA · Vision Encoder)"]
        TW["TransferWorkerLoop\n(NIXL UCX RDMA)"]
        MR --- POOL
        MR --- ATTN
    end

    WK --> OPS["External Kernel Library (laoyaoOps / CUDA / NCCL)"]
```

### Control-Plane vs. Execution-Plane Boundaries

| Layer | Component | Responsibility |
| --- | --- | --- |
| **Control (C++20)** | `InstanceRuntime` | Module wiring, sticky multi-source event wakeup loop (`Engine → Transfer → Scheduler`), graceful signal shutdown. |
| **Control (C++20)** | `Scheduler` & `DpRouter` | Global request lifecycle, chunked prefill & continuous batching, multi-DP load balancing (prefix affinity / least-load / round-robin with anti-herd virtual load), bounded multi-step overlap. Hardware- and page-ID-agnostic. |
| **Control (C++20)** | `KVManager` | Unified `PrefixManager` (chained SHA-256 + `mm-hash`), multi-tier `KVAllocator`, L1↔L2 watermark `Migrator`, and RAII lease management. Topology-agnostic. |
| **Control (C++20)** | `Engine` & `StepPlanPipeline` | Two-phase KV layout handshake, per-step translation of logical `StepPlan` into per-rank incremental `ExecutionPlan` (CP slicing, block-table deltas, L2 transfers, CUDA Graph buckets, EP lockstep/dummy metadata). Zero CUDA/weight access. |
| **Control (C++20)** | `TransferManager` | Cross-instance pull/export coordination, topology-aware `TransferPlanner` page coalescing, and async `IpcTransportBackend` dispatch. |
| **Control (C++20)** | `InstanceMonitor` | Side-channel, non-blocking collection separating hot `LoadSnapshot` (for routing) from `/metrics` and `/health` HTTP serving. |
| **Execution (Python)** | GPU Worker (`ModelRunner`) | Weight loading, GPU/shared-DRAM `Layer-First` pool allocation, incremental block-table updates, forward execution, Full CUDA Graph capture/replay, sampling, and background RDMA execution. |

---

## Core Design Highlights

1. **Unified Request State Machine & Upper-Bound Async Overlap**  
   All roles (`prefill`, `decode`, `hybrid`) share one lifecycle (`WAITING → READY → PROMPT → PROMPT_LAST → DECODE → DECODE_LAST → FINISHED`). During multi-step overlap and variable-length speculative decoding (`Q = 1 + K`), the control plane pre-reserves worst-case page/slot headroom without blocking on prior GPU outputs; the GPU worker autonomously tracks real sequence progress within the reserved boundary and settles exact confirmed tokens upon `StepResult`.  
   → [scheduler-step.md](docs/design/scheduler/scheduler-step.md) · [mtp.md](docs/design/worker/mtp.md)

2. **Zero-Copy KV Management Driven by Three RAII Leases**  
   - `PrefixPin`: shared read-only pin on published prefix blocks (reused across local hits and remote prefix exports).  
   - `PendingKV`: concurrent production deduplication (`produces=true` allocates target pages once; concurrent waiters piggyback) with atomic OOM rollback and cascading failure cancellation.  
   - `MigrationLease`: in-place L1↔L2 page relocation (H2D Promote / D2H Demote) with RAII rollback on abort.  
   → [kv-cache.md](docs/design/kv_manager/kv-cache.md) · [pending-kv.md](docs/design/kv_manager/pending-kv.md) · [migration-lease.md](docs/design/kv_manager/migration-lease.md)

3. **Three-Phase Pluggable `StepPlanPipeline`**  
   Per-step planning strictly executes across three ordered phases—`Topology` (`CpPlanner`) → `Resource` (`KvDeltaPlanner`, `KvTransferPlanner`) → `ExecutionMeta` (`CudaGraphPlanner`, `EpMetaPlanner`). Each planner is mounted only when its feature is enabled, keeping disabled paths zero-overhead and avoiding monolithic step builders.  
   → [step-plan-pipeline.md](docs/design/engine/step-plan-pipeline.md)

4. **Control-Plane Bucketed Full CUDA Graph**  
   The control plane selects Decode batch buckets and aligns lockstep DP/EP ranks before dispatch. Workers separate static graph buffers across metadata and activation domains, expose 3 minimal `AttentionBackend` hooks, and capture in descending bucket order to reuse memory pools.  
   → [cuda-graph.md](docs/design/worker/cuda-graph.md) · [cuda-graph-planner.md](docs/design/engine/cuda-graph-planner.md)

5. **Symmetric Pull Disaggregation & Heterogeneous Topology Mapping**  
   `TransferManager` treats P→D, P→P, and D→P uniformly through a 3-RPC `KVTransferService` (`GetPeerInfo`, `AcquireSource`, `ReleaseSource`) and two-phase `PromptLast` hold-until-release. `TransferPlanner` maps `Layer-First` contiguous byte pools across differing `num_blocks`, HBM↔DRAM tiers, sharded KDA states, and bidirectional `PCP (CP > 1) ↔ DP (CP = 1, HiSparse + L2)` with slice coalescing.  
   → [kv-transfer.md](docs/design/kv_transfer/kv-transfer.md) · [pcp.md](docs/design/worker/pcp.md) · [hisparse.md](docs/design/worker/hisparse.md)

6. **Prefix-Aware Multimodal Inference**  
   Multimodal inputs (`MultimodalItem`) are folded into block hashes via `mm-hash` ranges so prefix hits automatically skip redundant vision encoding. Uncached vision embeddings are computed on demand (with GPU embedding caching and `PCP` coordination) and spliced directly into text embeddings.  
   → [multimodal.md](docs/design/worker/multimodal.md)

---

## Feature Matrix

| Category | Capabilities |
| --- | --- |
| **Model & Attention** | Hybrid linear + sparse attention MoE (KDA + NoPE MLA/DSA + Latent MXFP4 MoE + Block AttnRes), Multi-Token Prediction (MTP) speculative decoding, Vision-Language multimodal pipelines. |
| **Parallelism & Scheduling** | `TP`, `DP` (prefix-affinity / least-load / round-robin with virtual load), `EP` (including EP-sharded Shared Experts with dual-stream Token-AG/Weight-AG overlap and MNNVL collectives), `CP` / Prefill Context Parallelism (`PCP` with page-striped KV pools), independent `kda_tp_size`, chunked prefill, continuous batching, multi-step async overlap. |
| **KV Cache & Quantization** | Chained SHA-256 + `mm-hash` hybrid prefix caching, host-wide shared L2 pinned DRAM pooling (`memfd` + hugepage option), watermark-driven async Demote/Promote (`cuMemcpyBatchAsync`), HiSparse hierarchical sparse MLA offloading (NUMA-local HostDRAM + Active Tail + token-level LRU Hot Cache), fine-grained cache dtypes (MLA `fp8_ds_mla`, Indexer `mxfp4`, Linear State `bf16`, Draft SWA `bf16`/`fp8`). |
| **Disaggregated Serving (PD)** | Symmetric Pull across P→D / P→P / D→P, NIXL UCX backend (`RDMA READ` & `RDMA WRITE`), heterogeneous `PCP ↔ DP+HiSparse+L2` direct transfer. |
| **Runtime, Sampling & Monitoring** | Full CUDA Graph (multi-bucket, EP/DP lockstep), stateless `(seed, pos)` sampling (Greedy / Top-K / Top-P / Min-P), CLI/YAML/ENV `ServerArgs` with fail-fast validation, Prometheus `/metrics` & `/health`. |

---

## Quick Start

### Prerequisites

- **C++20 Control Plane**: CMake `>= 3.20`, C++20 compiler, `gRPC`, `Protobuf`, `yaml-cpp`, `OpenSSL (Crypto)`
- **Python GPU Worker**: Python `>= 3.10`, PyTorch (CUDA), `laoyaoOps` kernel library, optional `nixl` for RDMA KV transfer

### Build & Run Tests

```bash
# Configure and build C++ control plane, binary, and test suite
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Run all C++ unit & control-plane integration tests
ctest --test-dir build --output-on-failure

# Run Python worker unit tests (requires GPU + PYTHONPATH)
PYTHONPATH=python pytest tests/worker/
```

### Deployment Examples

#### 1. Disaggregated Prefill Instance (`PCP8` + NIXL)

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

#### 2. Disaggregated Decode Instance (`DP8 + EP8 + KDA-TP8` + HiSparse + Full CUDA Graph + NIXL)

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

For full CLI/YAML options and validation rules, see [server-args.md](docs/design/config/server-args.md).

---

## Repository Layout & Documentation

```text
laoyaoInfer/
├── csrc/                        # C++20 control plane (~16.6K LOC)
│   ├── config/                  # Grouped ServerArgs (CLI / YAML / ENV) & fail-fast validation
│   ├── runtime/                 # InstanceRuntime assembly & sticky wakeup event loop
│   ├── scheduler/               # Scheduler, RequestIO/gRPC server, DpRouter, InFlightSteps
│   ├── kv_manager/              # KVManager, PrefixManager, KVAllocator, Migrator, RAII leases
│   ├── engine/                  # Engine, ParallelTopology, KVPoolBuilder, StepPlanPipeline, IPC
│   ├── kv_transfer/             # TransferManager, TransferPlanner, IpcTransportBackend
│   └── monitor/                 # InstanceMonitor & Prometheus HTTP server
├── python/laoyao_infer/         # Python GPU worker (~14.5K LOC)
│   ├── worker/                  # ModelRunner, RequestSlots, CudaGraphRunner, HiSparse
│   ├── kv_pool/                 # Layer-First HBM / shared HostDRAM pools & NUMA placement
│   ├── attention/               # Attention backends (KDA, MLA/DSA, SWA, HiSparse)
│   ├── models/ & layers/        # Model implementations, MoE, packed projections, norms
│   ├── spec_decode/             # MTP / speculative decoding runner & draft cache
│   ├── multimodal/              # Vision encoder, mm-hash alignment & GPU embed cache
│   ├── kv_transfer/             # Worker TransferWorkerLoop & NIXL UCX backend
│   ├── weights/                 # Weight loading & initialization
│   └── distributed/ & ipc/      # ParallelState (TP/DP/CP/EP/KDA-TP) & wire codec
├── protocol/                    # Protobuf / gRPC definitions (request & KV transfer services)
├── docs/design/                 # 30+ in-depth architectural design documents
└── tests/                       # C++ control-plane tests & Python GPU worker unit tests
```

For full architectural deep dives into every module, start from the [Design Documentation Index](docs/design/README.md).
