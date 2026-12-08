# PendingKV 待发布租约

> **这篇文档讲什么**：异步 KV 传输或同批并发前缀去重时，如何协调唯一生产者、共享等待方与失败回滚。  
> **核心设计**：通过 `KVManager::exchange()` 统一颁发 `PendingKV` 租约，同一页和缓存组只登记唯一生产者，完成凭原租约发布、失败或租约销毁自动级联撤销下游。

`KVManager::exchange(requests, completions, released)` 是调度边界的批量交接入口：每轮先结算生产回报，再释放退出请求，最后办理新申请。[KVManager 接口](../../../csrc/kv_manager/kv_manager.h) · [PendingKV 接口](../../../csrc/kv_manager/kv_lease/pending_kv.h)

## 申请与生产权

申请除了 `request_id` 和只追加的 `token_ids`，还可列出显式目标槽位（缓存组、页末及前置依赖下标 `after`）。每个目标按顺序对应 `PendingKV` 中的一段：

| 目标情况 | 申请结果 |
| --- | --- |
| 已在本地发布 | 段直接为 `Ready`，持有该槽位 `PrefixPin`，可单独读取 |
| 同一页哈希和缓存组已有生产者 | 共享同一段与同一 `production_id`（`produces == false`），订阅其进度 |
| 首次登记 | 当前租约取得唯一生产权（`produces == true`），并持续保护前置输入段 |

例如 A、B 前 12 个 token 相同之后分叉，两者都可依赖传入 `[8, 12)` 的同一任务 T，并在各自租约里分别负责分叉后的下一页。

## 回报、失败与归还

- **目标页托管与独占尾槽**：申请开启 `allocate_targets` 时，`exchange()` 一次性为所有 `produces == true` 段原子预留目标物理页挂在 `PendingKV::dst_pages()` 上由租约 RAII 托管（与 `MigrationLease` 共用回滚桥接，失败/析构自动退页）；`publish == false` 的目标（如 P→D 未满尾页与 KDA 活槽）不入全局索引，结算时原地装入 `RequestKV`。跨实例源端按外部 `BlockHash[]` 锁前缀亦复用同一 `exchange(page_hashes)` 入口，无状态返回 `Grant{matched_tokens, PrefixPin}`。
- **完成回报**：异步任务从发起起持有原 `PendingKV` 租约，完成后按依赖顺序提交 `Completion`（可手工传 `pages` 或 `Completion::succeed()` 直接结算托管页）。`KVManager` 校验原生产租约后发布或原地装入 `RequestKV`，共享读方立即可见 `Ready`；回报被拒绝时物理页引用仍归提交方或由租约析构回收。
- **失败与级联撤销**：任务失败时提交空物理页列表，或最后一份生产租约归还析构时，未交接的段自动转为 `Failed` 并级联撤销所有下游在途依赖，避免新请求挂接到失效任务。所有租约读写均在实例控制线程进行。
- **本地 L1↔L2 迁址的独立租约（`MigrationLease`）**：实例内部已发布槽位的水位降级（HBM→DRAM）无用户 `Request` 与依赖 DAG，由独立的 **`MigrationLease`** 承接（复用同一“成功走 `exchange()` 结算、失败/析构 RAII 自动回滚”范式，不侵入 `PendingKV` 的请求生产去重语义）。[迁址租约](migration-lease.md) · [KV 总体设计](kv-cache.md)
