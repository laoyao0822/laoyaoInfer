# 采样参数与 GPU 采样执行

> **这篇文档讲什么**：请求级 `SamplingParams` 从 gRPC 入站到 GPU Worker 的一次性透传边界、槽位参数驻留、无状态确定性随机数以及 `laoyaoOps` SM103 AOT 四档采样分流。  
> **核心设计**：采样参数仅在首步随 `NewRequestExec` 一次性下发（续步零 IPC 开销）；采样完全在 `CudaGraphRunner` 图外执行（对 Full Decode CUDA Graph 零侵入）；仅在各 DP 域的 `output_rank` 基于 CPU 标量镜像零同步分流至 `laoyaoOps` 融合核，再经一次微秒级 `tp_broadcast` 写回全部 TP 卡的 `last_sampled_token`。

## 参数定义与 Fail-Fast 校验

`SubmitRequest.sampling`（[request_service.proto](../../../csrc/scheduler/request/request_io/server/request_service.proto)）采用 proto3 `optional` 显式存在语义，避免只传 `temperature` 时 `top_p` 被误置为 `0.0`：

| 字段 | 类型 | 默认值 | 校验约束（入口 `RequestServer` & `RequestSlots` Fail-Fast） |
| --- | --- | --- | --- |
| `temperature` | `float` | `0.0`（Greedy） | 有限浮点数且 `>= 0.0` |
| `top_p` | `float` | `1.0`（不截断） | 有限浮点数且在 `(0.0, 1.0]` |
| `top_k` | `int32` | `0`（关闭过滤） | `>= 0`（`top_k == 1` 数学等价于 Greedy） |
| `seed` | `optional int64` | `nullopt` | 任意 64 位有符号整数；未指定时在入场随机生成 64 位种子 |

入口非法参数直接返回 gRPC `INVALID_ARGUMENT`，不进入调度队列；控制面链路 `GatewayRequest → NewRequestMeta → NewRequestExec → wire_codec` 全程无状态透传，不侵入 `Scheduler` 与 `KVManager`。[RequestIO](../scheduler/request/request-io.md) · [ExecutionPlan 协议](../engine/execution-plan.md)

## 槽位驻留与无状态确定性 PRNG

- **参数驻留（`RequestSlots`）**：按稳定 `req_slot` 驻留每请求 GPU 参数张量（`_temperatures`、`_top_p`、`_top_k`、`_seeds`）及轻量 CPU 标量镜像；入场时将 `top_k == 1` 归一为 `eff_temp = 0.0`（使混批仍可命中单遍快路径），退场 `free_requests()` 同步归零复位。
- **无状态 `(seed, pos)` 随机数**：每步采样使用请求固定 `seed` 与当前逻辑位置 `pos = req.end`（Prefill 末块为 `prompt_len`，Decode 步依次 `+1`）：
  - `gumbel_noised_argmax` 直接消费 `(seeds, pos)` 在算子内做 Murmur3 噪声；
  - `top_p_sample` / `top_k_top_p_sample` 通过 GPU 上向量化 32 位 Murmur3 哈希 `_uniform_from_seed_pos(seeds, pos)` 派生 `[0, 1)` 均匀浮点数（全非负低 32 位运算，零 host 同步、零 `torch.Generator` 循环）。
  - **不变量**：同一请求在单次 Prefill 与 Chunked Prefill、不同批大小/排列顺序、以及跨实例 P→D 交接前后具有完全一致的 `(seed, pos)` 序列，无需搬运任何 PRNG 状态。

## 四档零同步 AOT 分发与跨 TP 广播

`ModelRunner` 仅在 `rank == output_rank` 调用 `RequestSlots.sampling_metadata()`，纯靠 CPU 标量镜像判定本步采样档位（零 `.item()` / GPU 同步），并将 `logits` 路由至对应 `laoyaoOps` SM103 AOT 核（均原生支持同行混入 Greedy 行，零 `[B, V]` 概率张量物化）：

| 档位条件（针对本步 `sample=True` 请求） | 目标 AOT 核 | 额外 GPU 缓冲 |
| --- | --- | --- |
| 全批 Greedy（所有行 `eff_temp == 0`） | `laoyao_ops.argmax_sample` | 无（零分配零索引） |
| 仅 Temperature（无活跃 `top_k`，全部非 Greedy 行 `top_p == 1.0`） | `laoyao_ops.gumbel_noised_argmax` | `temps`, `seeds`, `pos` |
| 存在活跃 `top_p < 1.0` 且无活跃 `top_k` | `laoyao_ops.top_p_sample` | `temps`, `top_p`, `u(seeds, pos)` |
| 存在活跃 `top_k > 0` | `laoyao_ops.top_k_top_p_sample` | `temps`, `top_p`, `top_k`, `u(seeds, pos)` |

非 `output_rank` 的 TP 同伴跳过核函数与参数收集，直接通过 `ps.tp_broadcast` 接收 `[B_s] int32` 采样结果并原地更新 `RequestSlots.last_sampled_token`。[Plan 翻译与同步执行](plan-execution.md) · [Kimi K3.1 Pro 与 laoyaoOps 接入](kimi-k3.md)
