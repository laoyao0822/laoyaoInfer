# PrefixPin 持有的 KV 页与快照

> **这篇文档讲什么**：已发布前缀资源如何通过 `PrefixPin` 防止被误淘汰，以及该租约的归属与释放时机。  
> **核心设计**：`PrefixPin` 是只可移动的 RAII 租约，由 `KVManager` 在 `RequestKV` 中统一托管；最后一份 pin 解除后对应页才重新进入淘汰候选，Scheduler 无需单独维护。

`PrefixPin` 是已就绪 KV 页或状态快照的使用租约。`KVManager::exchange()` 在 `RequestKV` 中保存该租约并写入请求块表（同时随 `Grant` 返回只读引用，命中长度为零时为空）；资源由 `KVManager` 托管至裁剪或请求在途归零后经 `released` 退出。[公开声明](../../../csrc/kv_manager/kv_lease/prefix_pin.h)

## 接口概览

以单组 Full Attention、页长 4、命中前两页为例：

| 成员函数 | 返回什么 | 示例 |
| --- | --- | --- |
| `size()` | 保护的逻辑槽位数（跨多池的同一页计 1 项） | `pin.size() == 2` |
| `operator[](i)` | 第 `i` 个槽的只读 `PrefixResource`（含完整物理页列表 `pages`） | `pin[1]` 给出 `end = 8` 及其各池物理页 |

## 持有与归还

- `PrefixPin` 只可移动（移动赋值会先归还旧引用），析构或显式 `PrefixManager::unpin()` 时自动解锁资源。
- 多条请求可并发 pin 同一页：A 释放后 B 仍受保护，直到最后一份 pin 归还后该页才具备淘汰资格；此外 `PrefixManager::relocate()` 仅允许零 pin 或调用方持有唯一 pin（`pins == 1`）时原地迁址，避免任何活跃读者的 `PrefixPin::operator[]` 物理页视图被中途改写。[PrefixPin 实现](../../../csrc/kv_manager/kv_lease/prefix_pin.cpp) · [前缀复用](prefix-manager.md#操作语义与分级水位驱逐)
