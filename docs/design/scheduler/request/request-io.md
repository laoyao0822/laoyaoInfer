# RequestIO

Gateway 在提交前完成文本 tokenize，选定具体推理实例，通过明文 gRPC 双向流 `Run` 提交 `prompt_token_ids` 和生成参数。实例的启动参数 `role` 指定 Prefill 或 Decode 身份，请求的 `entry_stage` 指定本次进入的阶段。[网络协议](../../../../csrc/scheduler/request/request_io/server/request_service.proto)

每个实例只创建一个 `RequestServer`。主程序将实例监听地址传给 `RequestServer::start()`，各请求的流共用这个端点。服务内的收发线程通过 `RequestIO` 的两条 FIFO 队列与 Scheduler 交换消息。队列按需增长，流量控制由 Gateway 负责。

| 队列 | 谁写 | 谁读 |
| --- | --- | --- |
| 入站 | 收发线程把提交和取消消息按序入队 | Scheduler 在每个 step 组批前批量取一次 |
| 出站 | Scheduler 把 `RequestOutput` 入队并唤醒收发线程 | 收发线程按 `request_id` 找到原流，依次写回新增 token 和结束原因 |

Gateway 断线后，收发线程为已提交的请求补一次取消。P/D 交接成功时，出站事件 `handoff_complete` 结束 P 的本地流。Gateway 维护客户端连接，并用同一 `request_id` 向 D 提交请求，入口阶段为 Decode。[本地请求生命周期](request.md)

D 继续生成时需要恢复 P 已产生的首 token。当前出站事件可携带 `new_token_ids`，入站 `SubmitRequest` 的字段为请求 ID、prompt、生成参数和入口阶段。交接历史如何送达 D，留待跨实例传输接入时确定。

默认构建生成 `laoyao-infer`，内置的 gRPC 收发线程随实例启停。停机后，Scheduler 仍可取到最后的取消消息，晚到的输出由 `RequestIO` 丢弃。[队列接口](../../../../csrc/scheduler/request/request_io/request_io.h) · [收发线程接口](../../../../csrc/scheduler/request/request_io/server/request_server.h)
