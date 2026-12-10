
1 Scheduler 与执行 Engine 分离。每个推理实例（覆盖单共享域：同机 / 同 EP-NVLink-DRAM 共享域内的全部 DP × CP × TP × PP 的 GPU）仅启动唯一 1 个 C++ 控制进程。
C++ 主程序创建全局唯一的 Scheduler、KVManager 和 Engine，由原生事件循环驱动；Python 模型运行时位于各 rank 的 Worker 进程。Engine 通过异步 IPC 下发执行计划、汇总各 DP 域回包生成 StepResult，TransferManager 独立负责跨节点/L3 KV 搬运。
每个共享域实例有且只有一个全局 Scheduler 与一套 KVManager（避免多 DP 拆分 N+1 份 Scheduler/PrefixManager 割裂，原生支撑共享 DRAM、Dynamic CP/DP 与 MoE EP 锁步）。

2 	P、D 复用同一套调度和执行实现，严格分角色独立部署（不考虑 PD 混部）；P、D 实例各自的 L1（HBM）与 L2（DRAM）均接入各自的全局 PrefixManager。

3 KVManager 在控制进程内统一管理 PrefixManager 和 KVAllocator。
Scheduler 通过进程内 C++ 接口向 KVManager 查询容量、申请预留、提交和释放。


4 L2（整机 Host Pinned DRAM）作为内部共享池纳入 KVManager 与 KVAllocator，由同域内全部 GPU / DP / TP 共享动态池化（不按 GPU rank 静态切配额），HBM 存热页、DRAM 存冷页，有效容量严格等于 HBM + DRAM 可叠加；L3（SSD / 分布式集群缓存）保留为外部可插拔存储后端，当前暂不展开。

5 prefix cache 采用链式 block hash，PrefixManager 主体结构保持极简且无 Tier 侵入（PhysicalPage 自带 PoolId 自然表达所在池与层级）。
EvictionPolicy 作为单独组件，除满池兜底淘汰外，还统一承接按池/按 Tier 的水位驱逐决策（例如 HBM 高水位选冷页 Demote 到共享 DRAM、DRAM 高水位 Drop 最冷页，并为未来 Decode Sparse Offload 的活跃冷页降级预留策略扩展位）。

6 物理页由 KVAllocator 统一管理（底层复用纯整型引用计数 PageAllocator/GPUAllocator 语义），为每个 PoolId 标记 PoolTier（DeviceHBM / HostDRAM）与所属域，只保证：
物理页不会被重复分配，不会提前复用，也不会在仍有引用时释放；释放与降级目标由上层与 EvictionPolicy 决定，分配时按显式指定的目标存储池（target_pools）返回对应物理页 ID。计算落点与存储归属严格分离（前者按 Step 写在 StepPlan，后者按 Page 存在 KVManager 的 PhysicalPage{PoolId, PageId} 中，KVManager 不感知计算并行拓扑）。当前暂不实现 Decode Sparse Offload，仅在 KVAllocator、EvictionPolicy 与 ExecutionPlan 预留扩展位。

7 所有 KV 移动都表达为源 Residency 到目标 Residency 的 Transfer Job


8 request统一生命周期

WAITING
   ↓ 准入与资源预留成功
READY
   ↓ 开始计算
PROMPT
   ↓ Prompt 计算完成，但 KV 导出/传输等尚未完成
PROMPT_LAST
   ↓ KV 已就绪
DECODE
   ↓ 不再生成 token，但输出、保存、传输或资源释放尚未完成
DECODE_LAST
   ↓ 所有收尾工作完成
FINISHED

P 交接完成后走 PROMPT_LAST → FINISHED
D可以跳过PROMPT与PROMPT_LAST

9 Tokenization 可以是独立服务，Scheduler 收到 token IDs 后将请求登记为 WAITING，其余模型输入和 KV 就绪、完成本步容量预留后进入 READY


10 Scheduler 持续生成 StepPlan，Executor 异步执行并产生 StepResult；生成下一 Plan 不依赖上一 Result 返回。
凡是需要 CPU 在运行前动态决定、但 GPU 执行过程中不希望再回调 CPU 的内容，都应提前物化到 Plan 中

```
WorkPlan
├─ StepPlan                  # 一次可独立提交的调度单元
│  ├─ PrefillStepPlan
│  ├─ DecodeStepPlan
│  └─ EncodeStepPlan
│
├─ ExecutionPlan             # 本 Step 的执行组织
│  ├─ ParallelPlan           # TP / CP / SP / DP
│  ├─ KernelPlan             # Attention backend、kernel 选择
│  └─ GraphPlan              # eager / CUDA Graph、graph bucket
│
├─ InputPlan                 # 输入如何从 GPU/CPU/远端构造
├─ SamplingPlan              # 采样与输出配置
└─ TransferPlan              # KV / embedding 数据移动
```
11

```text
laoyaoInfer/csrc/
├── kv_manager/
│   ├── kv_manager.{h,cpp}              # Scheduler 的统一入口，协调命中、pin 和容量预留
│   │
│   ├── prefix_manager/
│   │   ├── prefix_manager.{h,cpp}      # 持有前缀索引，统一处理发布、查询、pin、释放和淘汰
│   │   ├── block_hash.{h,cpp}          # 链式 block hash
│   │   ├── components/                 # Full、SWA、recurrent/KDA 的恢复条件和保护范围
│   │   └── eviction_policy/            # 可替换的淘汰策略，例如 LRU
│   │
│   └── kv_allocator/
│       ├── kv_allocator.{h,cpp}        # 查询容量、预留、提交分配、归还物理页引用
│       ├── gpu_allocator.*             # 分配物理页 ID，跟踪引用和安全复用条件│
├── kv_transfer/
│   ├── transfer_manager.{h,cpp}        # 管理在途任务、资源句柄和完成状态
│   └── transfer_job.h                  # 源 Residency → 目标 Residency
│
└── engine/
    ├── plan/                           # 将 StepPlan 转为各 rank 的执行安排
    └── worker_channel.*                # 向 Worker 发送执行计划，接收结果和错误
```


12 Scheduler 生成一份各类硬件都能理解的逻辑 Plan，再由各自 ModelRuntime 编译成私有 Executable。

13 算子作为独立的库，支持单独构建、版本管理和分发，由 ModelRuntime 在执行进程内直接加载调用

14 权重加载与更新由独立组件 WeightManager 统一管理，支持从磁盘、远端运行实例或训练进程获取权重，启动时可优先复用已有实例的兼容权重

15 Scheduler 在 C++ 控制进程内把 StepPlan 交给 Engine。Engine 通过进程间通道向参与的 rank 异步下发执行计划，汇总执行结果或错误，以 StepResult 交回 Scheduler。
每个 rank 运行一个 Python Worker，按计划更新本地块表视图，驱动设备执行与 rank 间通信。跨进程的计划用页 ID 和块表增量引用 KV 数据。

16 Scheduler 和 Engine 各自拥有自己的 Plan，分别表达调度决策和执行安排

17 引擎不提供抢占或故障后的自动重算恢复,这部分由上层保证

18 Metrics 采用旁路、异步、尽力而为的采集与发布方式，不成为请求推进的依赖

19 编译缓存支持集群共享

20 laoyaoGateway 负责对外 API、提示词模板、tokenize 和 detokenize。`laoyaoInfer` 通过内部接口接收 token IDs 和生成参数，返回生成的 token IDs、结束状态或错误，由 Gateway 组装对外响应
P/D 交接时，Gateway 维持客户端连接，并用同一 request_id 向 D 提交请求。

laoyaoGateway 是集群的统一入口，负责客户端连接与流式响应、实例注册与发现、健康状态、负载均衡和流量控制。Gateway 将请求路由到由到具体推理实例”，并按 request_id 转发取消和返回结果。

21 一个 Prefill chunk 成功完成，表示该请求已经算好这一段的 KV，下一段可以接着使用

22 控制与执行职责划分与部署粒度（单个共享域实例 = 1 个 C++ InstanceRuntime 控制进程，统一覆盖该节点 / 该 EP-NVLink-DRAM 域内的全部 DP × CP × TP × PP 的 GPU；跨机单实例如 TP16/PP2/EP16 仅在主节点部署 1 套控制进程，从节点只跑 Worker；彼此无共享域的独立副本才各自部署 1 套由 laoyaoGateway 路由）：
- InstanceRuntime（C++，每共享域实例 1 个）：负责模块装配、控制线程事件循环与空闲唤醒、串联 Scheduler 与 Engine，以及信号优雅停机。
- Scheduler（C++，每共享域实例全局 1 个）：负责全局逻辑调度——决定“算谁、算哪段 [begin, end)、本步计算落点（compute_domains，按 Step 可变，支持 DP 亲和与 Dynamic CP）及写入目标存储池（target_pools）”，产出硬件无关的 StepPlan 并消费 StepResult；非 EP 时各 DP 域按各自在途深度独立推进不互锁，EP 锁步时一步排齐全部 DP 并触发 Dummy；不感知具体物理页号与 GPU 执行细节。
- Engine（C++，每共享域实例全局 1 个）：负责多卡全局执行协调——启动时汇总各卡 HBM 池与整机共享 DRAM 池规划 KVLayout，运行时按并行拓扑（DP/PP/CP/TP/EP）结合只读块表将 StepPlan 翻译为 per-rank 增量 ExecutionPlan（含 L2 per-layer 搬运指令），跨本地/远端通道调度并监控全部 Worker，汇总各 DP 域 output_ranks 回包与 MTP 结果交回 StepResult，不碰权重、CUDA 与算子。
- Worker（Python，每张 GPU 1 个）：负责单卡执行——加载权重、分配本卡 GPU KV/State Tensor 并共同 mmap 整机共享 /dev/shm L2 DRAM 池，按增量更新本地块表，执行前向计算、per-layer L2↔L1 传输、NCCL 通信与采样并返回结果，不管全局排队与前缀淘汰。

23 Engine 规划器按功能拆分与控制面预计算：
- 启动期与运行期分离：启动期 KVPoolBuilder 按拓扑一次性构建各域 HBM 池与整机共享 DRAM 池（物理池静态、MLA/DSA 共享池标记单写者去重；每步计算落点 compute_domains 与动态 CP/DP 切分留给运行期）；运行期通过统一的 per-step 入口（StepPlanner 流水线）每步产出各 rank 的 ExecutionPlan。
- 按特性独立拆分、按需挂载：PP、CP、Dynamic DP、EP、KV 增量（KvDeltaPlanner）、L2 搬运/迁址（MigrationPlanner）、CUDA Graph 等各自独立为 Planner，仅在对应功能开启时挂入流水线，避免单一大类膨胀且未开启零开销。
- 控制面预计算、减少 Worker 同步：跨卡路由、Dummy 步、CP 切分、PP/EP 对齐、per-layer L2 搬运计划与 Graph bucket 等均在控制面提前算完，以 optional 元数据写入 ExecutionPlan，Worker 拿到直接执行，避免运行期临时同步。

24 异步重叠与变长步进（多步在途、MTP）遵循“控制面按最坏上界备齐余量、事后按实结账；Worker 在已分配物理页内 GPU 全权自治”：控制面不等待上步 GPU 回包，按单步上界预先备好物理页与状态槽；Worker 在已分配边界内由 GPU 维护真实进度并自主完成映射、计算与推进，不做逐轮回滚；`StepResult` 回传实际进度后，控制面按实结算前缀发布与未触发槽位，尾页随请求结束统一释放。
