#include "kv_manager/pending_kv.h"

#include <algorithm>
#include <utility>

namespace laoyao::infer {

// 在途任务持有原租约。最后一份归还时，未完成的段已无生产者，等候方能看到失败。
PendingKV::~PendingKV() {
    auto producers = producers_.lock();
    for (auto& part : parts_) {
        auto& segment = *part.segment;
        if (part.produces && segment.state == State::Pending) finish(segment, producers.get());
    }
}

// 只有已经取得 pin 的结果可以转为 Ready。失败时级联关闭所有依赖它的在途下游段。
void PendingKV::finish(Segment& segment, Producers* producers, PrefixPin pin) {
    std::vector<std::shared_ptr<Segment>> owned;
    std::unique_lock<std::mutex> lock;
    if (producers) lock = std::unique_lock(producers->mutex);
    if (segment.state != State::Pending) return;
    if (pin.size()) {
        segment.state = State::Ready;
        segment.pin = std::move(pin);
        segment.inputs.clear();
        segment.dependents.clear();
        if (producers) {
            producers->by_key.erase(segment.key);
            ++producers->revision;
        }
        return;
    }

    std::vector<Segment*> failed{&segment};
    while (!failed.empty()) {
        auto* current = failed.back();
        failed.pop_back();
        if (current->state != State::Pending) continue;
        current->state = State::Failed;
        current->inputs.clear();
        if (producers) {
            producers->by_key.erase(current->key);
            ++producers->revision;
        }
        auto deps = std::move(current->dependents);
        for (const auto& weak : deps) {
            if (auto dep = weak.lock(); dep && dep->state == State::Pending) {
                failed.push_back(dep.get());
                owned.push_back(std::move(dep));
            }
        }
    }
}

// 同一生产的多个申请者在控制线程通过共享段观察前置输入。
bool PendingKV::Segment::inputs_ready() const {
    return std::ranges::all_of(inputs, [](const auto& input) { return input->state == State::Ready; });
}

// 查询只在复制一个页或一个生产者的元数据期间持锁。
std::unique_lock<std::mutex> PendingKV::Producers::try_read(std::optional<std::uint64_t>& version) const {
    std::unique_lock lock(mutex, std::try_to_lock);
    if (!lock || (version && *version != revision)) return {};
    version = revision;
    return lock;
}

// 失败段及其下游都已级联摘除，表内保留的均为仍可完成的生产。
std::optional<bool> PendingKV::Producers::try_contains(const PrefixKey& key,
                                                       std::optional<std::uint64_t>& version) const {
    const auto lock = try_read(version);
    if (!lock) return std::nullopt;
    return by_key.contains(key);
}

}  // namespace laoyao::infer
