# KV Cache 总体设计

> **这篇文档讲什么**：单个推理实例内本地 KV Cache 的模块分层、对外接口与复用/释放主链路。  
> **核心设计**：`KVManager` 对外收敛为 6 个请求级与只读接口，屏蔽物理池、淘汰和 `PrefixPin` 细节；内部以 `RequestKV` 托管 Full / SWA / KDA 块表，配合 `PrefixManager` 共享前缀、`KVAllocator` 跨池原子领页。

## 组件关系

每个推理实例通过一个 `KVManager` 管理本地设备 KV。完整页或状态快照在本地就绪并发布后，才能被其他请求命中。[KVManager 接口](../../../csrc/kv_manager/kv_manager.h)

```mermaid
flowchart TD
    S["Scheduler"] -->|exchange / prepare / confirm| K["KVManager"]
    S -.异步生产任务持有.-> W["PendingKV"]
    E_ENG["Engine / 路由"] -.capacities / search / find_request.-> K
    K -->|按请求托管块表与租约| R["RequestKV · GroupKV"]
    K -->|匹配 / 发布 / 淘汰| P["PrefixManager"]
    K -->|托管保护| H["PrefixPin"]
    K -->|按段登记生产权| W
    K -->|跨池原子预留与领页| A["KVAllocator → GPUAllocator"]
    P -->|选择淘汰目标| EV["EvictionPolicy"]
```

- **租约归属**：已就绪资源的 `PrefixPin` 由 `KVManager` 在 `RequestKV` 中托管，随裁剪或 `exchange(..., released)` 自动归还；仅在登记异步或共享生产目标（`targets`）时，外部在途任务另持一份 `PendingKV` 作为完成回报凭证。[请求账本](request-kv.md) · [前缀保护](prefix-pin.md) · [待发布租约](pending-kv.md)

## 对外 6 个接口

物理池编号、页号与预留机制全部封装在内部：

| 类别 | 接口 | 职责 |
| --- | --- | --- |
| **只读查询** | `capacities()` / `search()` / `find_request()` | 读取各池容量、近似前缀命中长度与单条请求真实块表（Engine 据此按 rank 生成增量） |
| **批量交接** | `exchange(requests, completions, released)` | 调度边界依次结算异步回报、释放退出请求的物理引用，并为新请求匹配前缀入表及登记生产目标 |
| **备齐显存** | `prepare(request_id, target_tokens)` | 同步已就绪异步段，按组件算净缺口，不足时自动淘汰可淘汰前缀再跨池原子领页；仍不足返回 `false` 且不改账本 |
| **确认发布** | `confirm(request_id, confirmed_inputs)` | GPU 回报后将新写满整页（Full/SWA）自动发布进 `PrefixManager`，再裁剪 SWA 出窗老页与 KDA 只读初态快照 |

## 选批前近似查询（`search`）

`search(requests, include_potential = false)` 供调度器或外部路由做非阻塞近似查询（逐页短锁，遇到锁争用近似视作未命中）：

- `ready_tokens`：当前已发布且所有必需缓存组都能恢复的最长前缀长度。
- `potential_tokens`：默认 `-1`；开启预测后计入仍在生产中的槽位（失败段及其下游已摘除），返回总可恢复长度。

## 共享匹配与在途生产

成批处理新增前缀需求时，重叠的页和缓存组只登记唯一生产者，分叉后的段分别分配生产权：[前缀复用](prefix-manager.md) · [物理页分配](kv-allocator.md)

| 资源情况 | KVManager 的处理 |
| --- | --- |
| 前缀已就绪且可恢复 | 匹配并将命中页写入 `RequestKV`，以 `PrefixPin` 和请求侧物理引用持续保护；最后一份 pin 解除后页仍可命中直到淘汰 |
| 所需段已有生产者 | 在申请方的 `PendingKV` 中标明前置依赖，复用同一次计算或传输 |
| 所需段尚无人生产 | 为缺失的页和缓存组登记唯一生产者，把发布权交给该任务 |

Worker 上报物理池布局、与 Engine 主循环对接及 `TransferManager` 跨节点搬运接入，属于后续集成。[组件与物理池模型](kv-allocator.md#组件与物理池模型)
