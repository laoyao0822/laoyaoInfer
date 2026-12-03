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
    segment.state = pin.size() ? State::Ready : State::Failed;
    segment.pin = std::move(pin);
    segment.inputs.clear();
    if (producers) producers->erase(segment.key);
}

// 同一生产的多个申请者在控制线程通过共享段观察前置输入。
bool PendingKV::Segment::inputs_ready() const {
    return std::ranges::all_of(inputs, [](const auto& input) { return input->state == State::Ready; });
}

}  // namespace laoyao::infer
