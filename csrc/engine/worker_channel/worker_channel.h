#pragma once

#include "engine/plan/execution_plan.h"
#include "engine/types/worker_handshake.h"

#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace laoyao::infer {

// Engine 与多 rank Worker 之间的抽象通信通道，隔离内存单测通道、单机 IPC 与跨机传输。
class WorkerChannel {
public:
    using WakeupCallback = std::function<void()>;

    virtual ~WorkerChannel() = default;

    // 注册异步事件唤醒回调（收到回包或检测到 Worker 异常退出时触发，可能来自后台线程）。
    virtual void set_wakeup(WakeupCallback callback) = 0;

    // 启动握手第 1 阶段：拉起/连入全部 rank Worker 并收集各卡显存与缓存组规格。
    [[nodiscard]] virtual std::vector<WorkerSpec> handshake_probe() = 0;
    // 启动握手第 2 阶段：按需创建跨进程共享内存段、下发对齐后的本地池分配方案，等待全部 Worker 完成分配就绪。
    virtual void init_kv(std::span<const KVInitPlan> plans,
                         std::span<const SharedRegionSpec> shared_regions = {}) = 0;
    // 只读返回 init_kv 阶段各 rank Worker 回报的跨实例传输注册元数据（未启用传输时为空）。
    [[nodiscard]] virtual std::span<const std::optional<WorkerTransferMeta>> worker_transfer_metas() const {
        return {};
    }
    // 移交各 rank 独立异步 KV 传输通道 fd（未启用传输通道时返回空；所有权转移给 IpcTransportBackend）。
    [[nodiscard]] virtual std::vector<int> take_transfer_fds() { return {}; }

    // 运行期向全部参与 rank 异步派发单步物理执行计划。
    virtual void dispatch(std::span<const ExecutionPlan> plans) = 0;
    // 非阻塞取出一条已到达的 Worker 回包；无可用回包时返回空。
    [[nodiscard]] virtual std::optional<WorkerOutput> try_recv_output() = 0;

    // 查询通道或任一 Worker 是否发生致命故障（正常时返回空）。
    [[nodiscard]] virtual std::optional<std::string> worker_error() const = 0;

    // 幂等关闭全部 Worker 与底层传输通道。
    virtual void shutdown() = 0;
};

}  // namespace laoyao::infer
