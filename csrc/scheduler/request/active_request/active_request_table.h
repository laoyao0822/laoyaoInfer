#pragma once

#include "scheduler/request/active_request/active_request.h"

#include <string>
#include <unordered_map>

namespace laoyao::infer {

// 每个实例的 Scheduler 独占一张表。移除请求后，指向它的指针失效。
class ActiveRequestTable {
public:
    // 登记成功时接管输入并返回表内对象。ID 重复时返回 nullptr，输入仍归调用方。
    [[nodiscard]] ActiveRequest* insert(GatewayRequest&& request);
    [[nodiscard]] ActiveRequest* find(const std::string& request_id);
    [[nodiscard]] bool erase_finished(const std::string& request_id);

private:
    std::unordered_map<std::string, ActiveRequest> requests_;
};

}  // namespace laoyao::infer
