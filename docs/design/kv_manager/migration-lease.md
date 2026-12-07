# MigrationLease 原地迁址租约

> **这篇文档讲什么**：实例内部 L1（HBM）与 L2（整机共享 DRAM）之间已发布前缀页异步迁址时，如何通过显式 RAII 租约统一管理源页保护、目标页预领、原子切址与异常回滚。  
> **核心设计**：`MigrationLease` 位于 `csrc/kv_manager/kv_lease/`，与 `PrefixPin`、`PendingKV` 职责正交；统一由 `KVManager::exchange()` 在调度边界颁发与结算，拷贝成功原子执行 `PrefixManager::relocate()` 并归还旧池物理页，失败或租约提前析构时由 RAII 自动退回预领目标页并解锁源页，**不在 `KVManager` 对外暴露散装 `commit_demote` 或裸页归还接口**。

## 三类 KV 租约的职责边界

`csrc/kv_manager/kv_lease/` 下三类租约互不重叠，共同闭环请求读写、异步生产与本地分级迁址：[KV 总体设计](kv-cache.md) · [前缀保护](prefix-pin.md) · [待发布租约](pending-kv.md)

| 租约 | 适用场景 | 持有资源 | 结算动作 | 析构（未结算）行为 |
| --- | --- | --- | --- | --- |
| **`PrefixPin`** | 已发布槽位的共享读保护 | 槽位 `pins` 计数（可并发多份） | 无需结算，用完即放 | `pins--` |
| **`PendingKV`** | 尚未发布槽位的新增生产（绑定用户 `Request`、依赖 DAG 与跨请求去重） | 唯一生产权 + 前置输入段 | `exchange()` 交回 → `publish_and_pin` | 标 `Failed` 并级联撤销下游等待方 |
| **`MigrationLease`** | 已发布槽位的实例内池间迁址（无用户 `Request`、无等待 DAG，如 HBM→DRAM 水位降级） | 源槽位**不刷 LRU 的独占 `PrefixPin`** + 已预领的目标池物理页 | `exchange()` 交回 → `relocate(pin, dst)` + 释放旧池页 | **RAII 自动回滚**：退回预领目标页 + 解除源 `PrefixPin` |

- **与 `TransferManager` 的边界**：`MigrationLease` 仅服务**单共享域实例内部**的 L1（HBM）↔ L2（整机共享 DRAM）迁址，由控制面追踪在途带宽并经 `Engine` 下发 `ExecutionPlan.transfers` 交由本实例 GPU Worker 异步拷贝；**跨实例（P→D）与 L3（SSD / 分布式存储）** 搬运仍归 `TransferManager` 独立负责。

## 接口与内部所有权

`MigrationLease` 不可复制、不可移动，统一以 `std::shared_ptr<const MigrationLease>` 形式颁发（与 `PendingKV` 同构），仅 `KVManager` 经友元权限驱动状态流转：[迁址租约接口](../../../csrc/kv_manager/kv_lease/migration_lease.h) · [KVManager 接口](../../../csrc/kv_manager/kv_manager.h) · [交换类型](../../../csrc/kv_manager/types/kv_exchange.h)

| 成员 | 可见性 | 语义 |
| --- | --- | --- |
| `migration_id()` | 公开只读 | 实例内单调递增的唯一迁址编号，可直接作为 `StepPlan` / `ExecutionPlan` / `WorkerOutput` 的 `transfer_id` |
| `state()` | 公开只读 | `Pending`（搬运在途）/ `Committed`（已原子切址落账）/ `Aborted`（已取消或回滚） |
| `key()` | 公开只读 | 被迁址槽位的 `PrefixKey{hash, group_id}` |
| `src_pages()` / `dst_pages()` | 公开只读 | 源物理页列表与已预领的目标物理页列表；`Scheduler` 仅经 `StepPlan::migrations` 与 `InFlightSteps` 透传并保活不透明租约句柄（不读取物理页号），`Engine` 侧专门的 `KvTransferPlanner` 据此结合 `PoolBindingTable` 与 `tp_shared` 生成各 rank 物理 `KVTransferOp`。[KvTransferPlanner](../engine/kv-transfer-planner.md) · [StepPlan](../scheduler/step-plan.md) |
| `src_pin_`（不刷 LRU） | 私有 | 通过 `PrefixManager::pin_for_migration()` 取得，锁住源槽位防止中途被删或重复选中，但**不触发 `on_access()`**，避免把冷页错误刷新为最热 LRU 时间戳 |
| 回滚弱引用（`weak_ptr`） | 私有 | 指向 `KVManager` 持有的回收桥接对象；租约比 `KVManager` 活得更久时弱引用自然失效，析构绝不悬空 |

### 多池槽位与 `tp_shared` 映射规则

同一逻辑槽位在多卡拓扑下可能占用多个物理页，目标页列表按 `PoolMeta` 自动规整：

- **单池降级（如 DP0 `HBM_0` → 共享 `DRAM`）**：`src_pages = [{HBM_0, p}]` → `dst_pages = [{DRAM, q}]`（1→1 拷贝）。
- **TP 非共享池（`tp_shared = false`）**：`src_pages = [{HBM_0, p0}, {HBM_1, p1}]` → `dst_pages = [{DRAM_0, q0}, {DRAM_1, q1}]`（各 rank 各自搬运本分片）。
- **MLA / DSA 共享 DRAM（`tp_shared = true`）**：多个 TP 副本 HBM 池映射到同一个 `tp_shared` 共享 DRAM 池时，目标页按 `dst_pool` 去重为单页 `dst_pages = [{DRAM_shared, q}]`（仅需单 rank D2H 写入，落账时一次性归还全部源 HBM 副本页，节省 `TP×` 主机内存）。

## `exchange()` 边界闭环与状态流转

所有异步回报与水位迁址统一收口在调度边界的 `KVManager::exchange(requests, completions, released, migrations, plan_watermark)` 中按严格顺序执行：

```mermaid
flowchart LR
    S1["1. settle(completions)<br/>结算 PendingKV 新生产"] --> S2["2. settle_migration(migrations)<br/>结算完成/失败的 MigrationLease<br/>立即回收旧 HBM 或退回 DRAM"]
    S2 --> S3["3. release_request(released)<br/>释放退出请求物理引用"]
    S3 --> S4["4. acquire(requests)<br/>新请求匹配并 pin 热前缀<br/>（避免刚变热就被降级）"]
    S4 --> S5["5. plan_watermark（按需开启）<br/>先 Drop 满水位 DRAM 叶页<br/>再为冷 HBM 颁发 MigrationLease"]
```

- **默认无副作用**：`plan_watermark` 默认关闭（`false`），调用方仅在调度边界显式开启并接管返回的 `BatchResult::migrations` 时才执行水位 Drop 与颁发新 `MigrationLease`，避免普通 `exchange()` 调用产生意外淘汰或临时分配。

### 5 种结束路径

| 场景 | 触发方式 | 内部落账行为 | 物理页与前缀索引结果 |
| --- | --- | --- | --- |
| **1. 正常降级成功** | Worker D2H 完成，`exchange()` 提交 `{lease, success=true}` | `PrefixManager::relocate(src_pin_, dst_pages_)` 校验 `slot.pins == 1`（仅本租约持有）→ 原地切址 `HBM → DRAM` 并原子释放 `src_pin_`；`KVAllocator` 释放旧 `HBM` 索引引用；`state = Committed` | `DRAM` 页归入 `PrefixIndex`；旧 `HBM` 引用归零回空闲池；槽位保留原冷 LRU 时间戳且父子链完好 |
| **2. 拷贝中途被命中变热** | 拷贝期间新请求命中该页（`pins >= 2`），随后提交 `{lease, success=true}` | `relocate(src_pin_, ...)` 检测到存在其他活跃读 pin → **拒绝迁址**；释放 `src_pin_` 并向 `KVAllocator` 归还预领的 `DRAM` 页；`state = Aborted`，回执返回 `false` | 活跃请求的 `PrefixPin` 与热 `HBM` 页丝毫未动；预领 `DRAM` 立刻归还 |
| **3. 拷贝失败或主动取消** | `exchange()` 提交 `{lease, success=false}` | 释放 `src_pin_`，向 `KVAllocator` 归还预领的 `DRAM` 页；`state = Aborted`，回执返回 `true` | 源 `HBM` 页完好保留在索引中；预领 `DRAM` 归还空闲池 |
| **4. 异常退出 / 直接丢弃租约** | Worker 崩溃或实例停机，最后一份 `shared_ptr<const MigrationLease>` 在 `Pending` 态析构 | `~MigrationLease()` 置 `Aborted`，经弱引用安全归还预领 `DRAM` 页并析构 `src_pin_` | 零物理页泄漏、零悬挂 pin；`KVManager` 先于租约销毁亦安全 |
| **5. 重复提交或跨实例误交** | 已非 `Pending` 或非本实例颁发的租约再次提交 | 直接拒绝并返回 `false`，无任何副作用 | 幂等安全 |
