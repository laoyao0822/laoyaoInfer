#pragma once

#include <memory>
#include <string>

namespace laoyao::infer {

class RequestIO;

// 每个推理实例持有一个服务。RequestIO 的寿命需覆盖该服务。
class RequestServer {
public:
    explicit RequestServer(RequestIO& io);
    ~RequestServer();

    // 实例主控线程调用。使用 0 端口时可通过 bound_port 获取实际端口。
    [[nodiscard]] bool start(const std::string& listen_address, int* bound_port = nullptr);
    // 随实例停机，等待在途 RPC 收尾。新实例使用新的 RequestIO。
    void stop();

private:
    class Impl;
    RequestIO& io_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace laoyao::infer
