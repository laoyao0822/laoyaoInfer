#include "scheduler/request/active_request/active_request_table.h"

#include <utility>

namespace laoyao::infer {

ActiveRequest* ActiveRequestTable::insert(GatewayRequest&& request) {
    std::string request_id = request.request_id;
    auto [entry, inserted] = requests_.try_emplace(std::move(request_id), std::move(request));
    return inserted ? &entry->second : nullptr;
}

ActiveRequest* ActiveRequestTable::find(const std::string& request_id) {
    auto entry = requests_.find(request_id);
    return entry == requests_.end() ? nullptr : &entry->second;
}

const ActiveRequest* ActiveRequestTable::find(const std::string& request_id) const {
    const auto entry = requests_.find(request_id);
    return entry == requests_.end() ? nullptr : &entry->second;
}

bool ActiveRequestTable::erase_finished(const std::string& request_id) {
    auto entry = requests_.find(request_id);
    if (entry == requests_.end() || entry->second.state() != RequestState::Finished) {
        return false;
    }
    requests_.erase(entry);
    return true;
}

}  // namespace laoyao::infer
