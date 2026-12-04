#pragma once

#include "scheduler/request/active_request/active_request.h"

#include <cstddef>
#include <string>
#include <unordered_map>

namespace laoyao::infer {

// 每个实例的 Scheduler 独占一张表。移除请求后，指向它的指针失效。
class ActiveRequestTable {
public:
    using Map = std::unordered_map<std::string, ActiveRequest>;
    using iterator = Map::iterator;
    using const_iterator = Map::const_iterator;

    // 登记成功时接管输入并返回表内对象。ID 重复时返回 nullptr，输入仍归调用方。
    [[nodiscard]] ActiveRequest* insert(GatewayRequest&& request);
    [[nodiscard]] ActiveRequest* find(const std::string& request_id);
    [[nodiscard]] const ActiveRequest* find(const std::string& request_id) const;
    [[nodiscard]] bool erase_finished(const std::string& request_id);

    [[nodiscard]] std::size_t size() const { return requests_.size(); }
    [[nodiscard]] bool empty() const { return requests_.empty(); }
    iterator begin() { return requests_.begin(); }
    iterator end() { return requests_.end(); }
    const_iterator begin() const { return requests_.begin(); }
    const_iterator end() const { return requests_.end(); }
    const_iterator cbegin() const { return requests_.cbegin(); }
    const_iterator cend() const { return requests_.cend(); }

private:
    Map requests_;
};

}  // namespace laoyao::infer
