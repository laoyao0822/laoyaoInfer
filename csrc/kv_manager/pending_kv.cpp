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

// 只有已经取得 pin 的结果可以转为 Ready。失败和撤销共用同一归还路径。
void PendingKV::finish(Segment& segment, Producers* producers, PrefixPin pin) {
    std::unique_lock<std::mutex> lock;
    if (producers) lock = std::unique_lock(producers->mutex);
    segment.state = pin.size() ? State::Ready : State::Failed;
    segment.pin = std::move(pin);
    segment.inputs.clear();
    if (producers) {
        producers->by_key.erase(segment.key);
        ++producers->revision;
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

// 只在所查槽位缺失时回溯原生产记录。每次持锁最多读取一条依赖。
std::optional<bool> PendingKV::Producers::try_viable(const PrefixKey& key, std::optional<std::uint64_t>& version,
                                                    std::unordered_map<std::uint64_t, bool>& known) const {
    std::uint64_t id;
    {
        const auto lock = try_read(version);
        if (!lock) return std::nullopt;
        const auto it = by_key.find(key);
        if (it == by_key.end()) return false;
        if (it->second->inputs.empty()) return true;
        id = it->second->production_id;
    }
    if (auto it = known.find(id); it != known.end()) return it->second;

    struct Frame {
        PrefixKey key;
        std::uint64_t id;
        std::size_t next_input = 0;
    };
    std::vector<Frame> path{{key, id}};
    while (!path.empty()) {
        auto& current = path.back();
        std::optional<Frame> parent;
        {
            const auto lock = try_read(version);
            if (!lock) return std::nullopt;
            const auto& inputs = by_key.at(current.key)->inputs;
            if (current.next_input < inputs.size()) {
                const auto& input = *inputs[current.next_input++];
                if (input.state == State::Ready) continue;
                if (input.state == State::Failed) break;
                parent.emplace(input.key, input.production_id);
            }
        }
        if (!parent) {
            known.emplace(current.id, true);
            path.pop_back();
        } else if (auto it = known.find(parent->id); it == known.end()) {
            path.push_back(*parent);
        } else if (!it->second) {
            break;
        }
    }
    // 遇到失败的前置生产时，当前路径上的每一段都依赖它。
    for (const auto& frame : path) known.emplace(frame.id, false);
    return path.empty();
}

}  // namespace laoyao::infer
