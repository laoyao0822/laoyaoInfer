# InstanceRuntime 实例运行时

> **这篇文档讲什么**：单个推理实例如何装配各子模块、用空闲唤醒驱动控制线程，并在收到停机信号时安全收尾。  
> **核心设计**：由 `csrc/runtime/` 统一持有实例级组件与控制循环，`Scheduler` 与 `Engine` 彼此解耦；通过多源粘性 `WakeupSignal` 消除空转且杜绝丢唤醒竞态。

## 模块装配

`InstanceRuntime` 按无环依赖与安全析构顺序持有实例组件：`WakeupSignal` → `RequestIO` → `RequestServer` → `InstanceMonitor` → `MonitorHttpServer` → `Engine` → `KVManager` → `Scheduler`（确保业务模块先销毁、`InstanceMonitor` 后销毁，观察者指针不悬空；同时保留无 `Engine` 轻量构造兼容纯调度测试，后续 `TransferManager` 亦直接在此装配）。

```mermaid
flowchart LR
    IO["RequestIO / RequestServer"] -.notify.-> W["WakeupSignal<br/>多源粘性唤醒"]
    ENG["Engine（回包 / 崩溃）"] -.notify.-> W
    SIG["SIGINT / SIGTERM"] -.stop.-> W
    W --> LOOP["InstanceRuntime 控制线程循环"]
    LOOP --> S["Scheduler<br/>apply_result() / step()"]
    LOOP --> E["Engine<br/>poll_result() / submit() / submit_cleanup()"]
    LOOP -.步末统一采样发布.-> MON["InstanceMonitor<br/>LoadSnapshot / MetricsSnapshot"]
```

## 空闲等待与防丢唤醒

控制线程采用**先清标记、再推进、无活才睡**的循环顺序：

1. 调用 `clear()` 清空上一轮的唤醒标记；
2. 消费已返回的 `StepResult`（`Engine::poll_result()` → `Scheduler::apply_result()`，统一承接计算步回包与 `step_id = nullopt` 的纯搬运收齐回执），再调用 `Scheduler::step()`；
3. 若产出新的 `StepPlan` 则异步提交并直接进入下一轮；当无在途计算步但仍有待清理退场请求或残留跨步异步搬运（`in_flight_step_count() == 0 && in_flight_migration_count() > 0`）时，调用一次 `Engine::submit_cleanup()`（允许 `finished_ids` 为空）通知各 Worker 排空并回传 `WorkerOutput(step_id = nullopt, ...)`；均无活可干时调用 `wait()` 挂起，直到任意外部事件触发 `notify()` 或 `stop()`。

只要外部线程在 `clear()` 之后调用 `notify()`，粘性标记会保证 `wait()` 立即返回，不会丢失唤醒；空闲期间控制线程挂起零空转。

## 启停与优雅收尾

1. **启动**：`main.cpp` 根据 `engine.model_path` 是否非空决定是否经 `build_worker_launch_config()` + `IpcWorkerChannel` 装配完整多卡 `Engine`；`start()` 先执行 `Engine::start()` 握手建池并反建 `KVManager`、`Scheduler` 与 `InstanceMonitor`，再启动 `RequestServer`（gRPC 数据面），若配置了 `monitor.monitor_address` 则同步拉起旁路 `MonitorHttpServer` 线程（`/health`、`/load`、`/metrics`）；`run()` 在主控线程进入事件循环。
2. **停机**：信号线程通过 POSIX `sigwait` 捕获 `SIGINT`/`SIGTERM` 后只调用 `stop()` 唤醒控制循环；运行中检测到 Worker 崩溃时立即置 `InstanceMonitor::set_healthy(false)`、排空在途失败结果并触发停机。
3. **收尾**：控制循环退出后，主控线程先将 `InstanceMonitor::set_healthy(false)`（通知 `/health` 返回 `503` 摘流），再依次调用 `RequestServer::stop()`（结束在途 RPC 并补发断线取消）、排空已有结果并执行 `Engine::shutdown()`，最后停止旁路 `MonitorHttpServer` 并干净退出进程。[唤醒信号](../../../csrc/runtime/wakeup_signal.h) · [运行时接口](../../../csrc/runtime/instance_runtime.h) · [运行态观测](../monitor/instance-monitor.md) · [Engine 总览](../engine/engine.md) · [单步调度](../scheduler/scheduler-step.md) · [请求收发](../scheduler/request/request-io.md)
