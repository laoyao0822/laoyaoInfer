# PrefixPin 持有的 KV 页与快照

`PrefixPin` 是已就绪的 KV 页或状态快照的使用租约。`KVManager::exchange` 在 `RequestKV` 中保存该租约并写入请求块表（同时随 `Grant` 返回只读引用，命中长度为零时为空）；资源由 `KVManager` 托管至裁剪或请求在途归零后经 `released` 退出，Scheduler 无需单独维护 `PrefixPin`。

## 当前 C++ 接口

`PrefixPin` 提供两个只读方法。下面以只有一个 Full Attention 组、每页 4 个 token、命中前两页为例。[公开声明](../../../csrc/kv_manager/kv_lease/prefix_pin.h)

| 公开成员函数 | 返回什么 | 例子 |
| --- | --- | --- |
| `std::size_t size() const` | 当前保护的逻辑槽位数。一份 KV 页或快照跨多个池时，仍计 1 项。 | `pin.size()` 返回 2。 |
| `const PrefixResource& operator[](std::size_t i) const` | 借用第 `i` 个槽的完整资源记录，`pages` 给出已登记的全部物理页。下标从 0 起，须小于 `size()`。 | 若第二页分片在池 2 的页 7 和池 5 的页 3，`pin[1]` 的 `end = 8`，其 `pages` 依次含这两项。 |

通过 `pin[i]` 取得的资源引用在 pin 持有期间有效。按键取得单个槽位时，`pin.size()` 为 1。整段前缀的命中长度从匹配结果的 `matched_tokens` 字段读取。[资源定义](../../../csrc/kv_manager/prefix_manager/prefix_resource.h) · [匹配结果](prefix-manager.md#匹配边界)

## 转交与归还

`PrefixPin()` 默认构造一个空 pin。对象只可移动。移动构造 `PrefixPin(PrefixPin&&)` 将持有权交给新对象，移动赋值 `operator=(PrefixPin&&)` 会先归还目标对象原来的引用，再接手新的引用。

请求退出或槽位裁剪时，`KVManager` 释放对应的 `PrefixPin` 引用；最后一份引用释放时，`~PrefixPin()` 自动解锁资源。直接持有独占 pin 的索引调用方也可通过 `PrefixManager::unpin(pin)` 提前归还。若 A、B 各自持有页 42，A 释放后 B 仍可继续读取，直到最后一份 pin 归还后该页才具备淘汰资格。[PrefixPin 实现](../../../csrc/kv_manager/kv_lease/prefix_pin.cpp)
