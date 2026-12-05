
1 Scheduler 与执行 Engine 分离。每个实例以独立的 C++ 可执行文件启动控制进程。
C++ 主程序创建 Scheduler 和 KVManager，由原生事件循环驱动。Python 模型运行时位于各 rank 的 Worker 进程
每个实例设一个 C++ 主控运行 Scheduler 和 KVManager，每个 rank 运行一个 Python Worker。Engine 通过异步 IPC 下发执行计划、汇总 StepResult，TransferManager 独立负责 KV 搬运。。
每个实例有且只有一个scheduler

2 	P、D 复用同一套调度和执行实现，每个推理实例独立运行一个 Scheduler。

3 KVManager 在控制进程内统一管理 PrefixManager 和 KVAllocator。
Scheduler 通过进程内 C++ 接口向 KVManager 查询容量、申请预留、提交和释放。


4 dram/ssd kv cache作为外部单独的进程以及组建存在

5 prefix cache采用block hash
EvictionPolicy 作为单独的组件负责容量驱逐决策

6 gpu层面的memory 统一由GPUAllocator管理 只保证：
物理页不会被重复分配，不会提前复用，也不会在仍有引用时释放，释放哪些由上层决定，分配时返回给上层对应的id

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

22 控制与执行职责划分与部署粒度（每 DP 推理实例 = 1 个 InstanceRuntime 进程；跨机单实例如 TP16/PP2 仅在主节点部署 1 套控制进程，从节点只跑 Worker；多机 DP 则每 DP 副本各部署 1 套）：
- InstanceRuntime（C++，每实例 1 个）：负责模块装配、控制线程事件循环与空闲唤醒、串联 Scheduler 与 Engine，以及信号优雅停机。
- Scheduler（C++，每实例 1 个）：只负责逻辑调度——决定“算谁、算哪段 [begin, end)”，产出硬件无关的 StepPlan 并消费 StepResult，不感知并行拓扑、物理页号与 GPU 执行。
- Engine（C++，每实例 1 个）：负责多卡全局执行协调——启动时汇总各卡显存规划 KVLayout，运行时按并行拓扑（TP/PP/CP/EP）结合只读块表将 StepPlan 翻译为 per-rank 增量 ExecutionPlan，跨本地/远端通道调度并监控全部 Worker，汇总回包与 MTP 结果交回 StepResult，不碰权重、CUDA 与算子。
- Worker（Python，每张 GPU 1 个）：负责单卡执行——加载权重与分配本卡 GPU KV/State Tensor，按增量更新本地块表，执行前向计算、NCCL 通信与采样并返回结果，不管全局排队与前缀淘汰。

23 Engine 规划器按功能拆分与控制面预计算：
- 启动期与运行期分离：启动期 KVPoolBuilder 按拓扑一次性构建静态物理显存池与绑定表（物理池静态、动态 CP/DP 槽位落点留给运行期）；运行期通过统一的 per-step 入口（StepPlanner 流水线）每步产出各 rank 的 ExecutionPlan。
- 按特性独立拆分、按需挂载：PP、CP、Dynamic DP、EP、KV 增量（KvDeltaPlanner）、CUDA Graph 等各自独立为 Planner，仅在对应功能开启时挂入流水线，避免单一大类膨胀且未开启零开销。
- 控制面预计算、减少 Worker 同步：跨卡路由、Dummy 步、CP 切分、PP/EP 对齐与 Graph bucket 等均在控制面提前算完，以 optional 元数据写入 ExecutionPlan，Worker 拿到直接执行，避免运行期临时同步。
