# RequestIO

> **这篇文档讲什么**：Gateway 与单个推理实例之间如何通过 gRPC 双向流收发请求与流式输出，以及收发线程与调度线程的队列边界。  
> **核心设计**：独立 `RequestServer` 线程负责 gRPC 异步网络 I/O，通过 `RequestIO` 的入站/出站双 FIFO 队列与控制线程解耦，并支持唤醒回调避免忙等。

Gateway 在提交前完成 tokenize 并选定实例，通过明文 gRPC 双向流 `Run` 提交 `prompt_token_ids`、生成与采样参数（校验规则见 [采样参数与 GPU 采样执行](../../worker/sampling.md)）与 `entry_stage`（实例启动参数 `role` 决定 Prefill / Decode / Hybrid 身份）。[网络协议](../../../../csrc/scheduler/request/request_io/server/request_service.proto)

每个实例创建一个 `RequestServer`，各请求流共用监听端点，通过 `RequestIO` 两条按需增长的 FIFO 队列与控制线程通信（流量控制由 Gateway 负责）：

| 队列 | 写方 | 读方 |
| --- | --- | --- |
| 入站 | 收发线程按序入队提交/取消消息并触发调度唤醒 | Scheduler 每轮批量取一次快照 |
| 出站 | Scheduler 入队 `RequestOutput` 并唤醒收发线程 | 收发线程按 `request_id` 写回原流 |

- **断线与交接**：Gateway 断线后收发线程自动补发取消；P/D 交接成功时 `handoff_complete` 结束 P 本地流，Gateway 再用同一 `request_id` 以 Decode 阶段提交到 D（P 首 token 交接历史传输留待跨实例传输接入时确定）。[本地请求生命周期](request.md)
- **停机收尾**：默认构建生成 `laoyao-infer`，停机后控制线程仍可取走最后的取消消息，晚到的输出由 `RequestIO` 自动丢弃。[队列接口](../../../../csrc/scheduler/request/request_io/request_io.h) · [收发线程接口](../../../../csrc/scheduler/request/request_io/server/request_server.h)
