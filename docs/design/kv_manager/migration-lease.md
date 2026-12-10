# MigrationLease 原地迁址租约

> **这篇文档讲什么**：实例内部 L1（HBM）与 L2（整机共享 DRAM）之间已发布前缀页双向异步迁址（Demote 降级与 Promote 升迁）时，如何通过显式 RAII 租约统一管理源页保护、目标页归属、原子切址与异常回滚。  
> **核心设计**：`MigrationLease` 位于 `csrc/kv_manager/kv_lease/`，通过 `Kind::Demote` / `Kind::Promote` 统一表达双向本地迁址；`Demote` 在 `KVManager::exchange(..., plan_watermark=true)` 颁发，`Promote` 仅在启用 L2 且请求选批调用 `KVManager::prepare()` 命中 DRAM 前缀时按需颁发；双向租约均独立持有源页 `src_pin_` 与目标页引用计数（`dst_pages_`），统一在 `KVManager::exchange()` 边界结算、异常或析构由 RAII 统一回滚（天然支持跨步异步回执，即使 Promote 所属请求已提前退场也不悬空），**不在 `KVManager` 对外暴露散装 `commit_demote` / `commit_promote` 或裸页归还接口**。

## 三类 KV 租约的职责边界

`csrc/kv_manager/kv_lease/` 下三类租约互不重叠，共同闭环请求读写、异步生产与本地分级迁址：[KV 总体设计](kv-cache.md) · [前缀保护](prefix-pin.md) · [待发布租约](pending-kv.md)

| 租约 | 适用场景 | 持有资源 | 结算动作 | 析构（未结算）行为 |
| --- | --- | --- | --- | --- |
| **`PrefixPin`** | 已发布槽位的共享读保护 | 槽位 `pins` 计数（可并发多份） | 无需结算，用完即放 | `pins--` |
| **`PendingKV`** | 尚未发布槽位的新增生产（绑定用户 `Request`、依赖 DAG 与跨请求去重） | 唯一生产权 + 前置输入段 | `exchange()` 交回 → `publish_and_pin` | 标 `Failed` 并级联撤销下游等待方 |
| **`MigrationLease`** | 已发布槽位的实例内池间双向迁址（`Demote`：HBM→DRAM 水位降级；`Promote`：DRAM→HBM 命中升迁） | `Demote`：不刷 LRU 的源 `PrefixPin` + 预领 DRAM 目标页引用；`Promote`：源 DRAM 共享读 `PrefixPin` + 目标 HBM 页独立引用（与 `RequestKV` 各自持一份引用，零额外显存） | `exchange()` 交回 → `Demote` 独占 `relocate` 移交目标页引用；`Promote` 机会式 `relocate` 回 HBM 移交目标页引用（并发 pin 时释放租约侧引用并保 DRAM 副本） | **RAII 统一回滚**：双向均退回租约持有的 `dst_pages_` 引用 + 解锁 `src_pin_`（不误删 `RequestKV` 自持的 HBM 引用，且请求提前退场时目标页仍保活） |

- **与 `TransferManager` 的边界**：`MigrationLease` 仅服务**单共享域实例内部**的 L1（HBM）↔ L2（整机共享 DRAM）迁址，由控制面追踪在途带宽并经 `Engine` 下发 `ExecutionPlan.transfers` 交由本实例 GPU Worker 异步拷贝；**跨实例（P→D）与 L3（SSD / 分布式存储）** 搬运仍归 `TransferManager` 独立负责。

## 接口与内部所有权

`MigrationLease` 不可复制、不可移动，统一以 `std::shared_ptr<const MigrationLease>` 形式颁发（与 `PendingKV` 同构），由内部协作者 `TieredMigrator`（仅在实例配置 `HostDRAM` 池时实例化）经友元权限统一创建与结算，对外仍经 `KVManager` 暴露：[迁址租约接口](../../../csrc/kv_manager/kv_lease/migration_lease.h) · [分级迁址协作者](../../../csrc/kv_manager/tiered_migrator.h) · [KVManager 接口](../../../csrc/kv_manager/kv_manager.h) · [交换类型](../../../csrc/kv_manager/types/kv_exchange.h)

| 成员 | 可见性 | 语义 |
| --- | --- | --- |
| `migration_id()` | 公开只读 | 实例内单调递增的唯一迁址编号，可直接作为 `StepPlan` / `ExecutionPlan` / `WorkerOutput` 的 `transfer_id` |
| `kind()` | 公开只读 | `Demote`（HBM → DRAM 后台水位降级）或 `Promote`（DRAM → HBM 按需命中升迁） |
| `state()` | 公开只读 | `Pending`（搬运在途）/ `Committed`（已落账）/ `Aborted`（已取消或回滚） |
| `key()` | 公开只读 | 被迁址槽位的 `PrefixKey{hash, group_id}` |
| `src_pages()` / `dst_pages()` | 公开只读 | 源物理页列表与已预领的目标物理页列表；`Scheduler` 仅经 `StepPlan::migrations` 与 `InFlightSteps` 透传并保活不透明租约句柄（不读取物理页号），`Engine` 侧专门的 `KvTransferPlanner` 据此结合 `PoolBindingTable` 与 `tp_shared` 生成各 rank 物理 `KVTransferOp`。[KvTransferPlanner](../engine/kv-transfer-planner.md) · [StepPlan](../scheduler/step-plan.md) |
| `src_pin_` | 私有 | `Demote` 经 `PrefixManager::pin_for_migration()` 取得（不刷 LRU，防止污染冷热顺序）；`Promote` 经 `PrefixManager::pin_ready()` 取得（支持多 DP 并发读保护并刷新热点时间戳） |
| 回滚弱引用（`weak_ptr`） | 私有 | 双向租约统一持有指向 `KVManager` 的目标页回收桥接；未结算即析构或 `abort()` 时统一释放租约自持的 `dst_pages_` 引用并解锁 `src_pin_` |

### 多池槽位与 `tp_shared` 映射规则

同一逻辑槽位在多卡拓扑下可能占用多个物理页，目标页列表按 `PoolMeta` 自动规整：

- **单池降级（如 DP0 `HBM_0` → 共享 `DRAM`）**：`src_pages = [{HBM_0, p}]` → `dst_pages = [{DRAM, q}]`（1→1 拷贝）。
- **TP 非共享池（`tp_shared = false`）**：`src_pages = [{HBM_0, p0}, {HBM_1, p1}]` → `dst_pages = [{DRAM_0, q0}, {DRAM_1, q1}]`（各 rank 各自搬运本分片）。
- **MLA / DSA 共享 DRAM（`tp_shared = true`）**：
  - **Demote**：多个 TP 副本 HBM 池映射到同一个 `tp_shared` 共享 DRAM 池时，目标页按 `dst_pool` 去重为单页 `dst_pages = [{DRAM_shared, q}]`（仅 `tp_rank == 0` 单写，落账时归还全部源 HBM 副本页）；
  - **Promote**：单共享 DRAM 源页 `src_pages = [{DRAM_shared, q}]` 扇出至目标 DP 域对应 HBM 池，该 DP 域全部 TP rank 并发从共享 DRAM 读入各自本地 HBM。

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

### 结束路径（Demote 与 Promote）

| 场景 | 触发方式 | 内部落账行为 | 物理页与前缀索引结果 |
| --- | --- | --- | --- |
| **1. Demote 正常成功** | Worker D2H 完成，`exchange()` 提交 `{lease, success=true}` | `PrefixManager::relocate(src_pin_, dst_pages_)` 校验 `slot.pins == 1` → 原地切址 `HBM → DRAM` 并原子释放 `src_pin_`；释放旧 `HBM` 索引引用；`state = Committed` | `DRAM` 页归入 `PrefixIndex`；旧 `HBM` 引用归零回空闲池；保留原冷 LRU 时间戳且父子链完好 |
| **2. Demote 中途变热** | D2H 期间新请求命中该页（`pins >= 2`），随后提交 `{lease, success=true}` | `relocate(src_pin_, ...)` 检测到存在其他活跃读 pin → **拒绝迁址**；释放 `src_pin_` 并归还预领的 `DRAM` 页；`state = Aborted`，回执返回 `false` | 活跃请求的 `PrefixPin` 与热 `HBM` 页丝毫未动；预领 `DRAM` 立刻归还 |
| **3. Promote 成功（无并发 Pin）** | Worker H2D 完成，`exchange()` 提交 `{lease, success=true}` 且 `slot.pins == 1` | `relocate(src_pin_, dst_pages_)` 原地切址 `DRAM → HBM` 并原子释放 `src_pin_`；将租约自持的 `dst_pages_` 引用直接移交 `PrefixIndex`，释放旧 `DRAM` 索引引用；`state = Committed` | 索引切回热 HBM（后续请求直接 L1 命中，零重复 H2D）；旧 DRAM 页释放；若请求仍在运行则继续持有其自身 HBM 引用 |
| **4. Promote 成功（多 DP / 并发 Pin）** | Worker H2D 完成，但此时其他请求或外层 `Grant.pin` 仍在读 Pin 该 DRAM 槽（`pins >= 2`） | `relocate` 返回空（保护其他并发读者视图）→ 释放租约自持的 `dst_pages_` 引用与 `src_pin_` 并置 `state = Committed`，回执返回 `true` | 共享 DRAM 副本完好供其他域继续读取；本请求正常使用已拷好的私有 HBM 页并在退场时归还 |
| **5. 拷贝失败 / 提前析构** | 提交 `{lease, success=false}` 或 `Pending` 态析构 | `state = Aborted`；双向统一归还租约自持的 `dst_pages_` 引用并解锁 `src_pin_`（`Promote` 请求自身的 HBM 引用仍随请求退场由 `RequestKV` 释放） | 零物理页泄漏、零二次释放、零悬挂 pin、跨步异步回执零悬空 |
| **6. 重复提交或跨实例误交** | 已非 `Pending` 或非本实例颁发的租约再次提交 | 直接拒绝并返回 `false`，无任何副作用 | 幂等安全 |
