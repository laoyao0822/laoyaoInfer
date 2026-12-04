#include "check.h"
#include "config/groups/scheduler_args.h"
#include "scheduler/in_flight_steps.h"

#include <stdexcept>

using namespace laoyao::infer;

namespace {

template <class Operation>
bool rejects(Operation operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void scheduler_args_defaults_and_validation() {
    const SchedulerArgs defaults;
    CHECK(defaults.max_batch_size == 128);
    CHECK(defaults.max_batch_tokens == 16384);
    CHECK(defaults.chunked_prefill_size == 16384);
    CHECK(defaults.max_in_flight_steps == 2);
    validate_scheduler_args(defaults);

    CHECK(rejects([] { validate_scheduler_args({.max_batch_size = 0}); }));
    CHECK(rejects([] { validate_scheduler_args({.max_batch_tokens = 0}); }));
    CHECK(rejects([] { validate_scheduler_args({.chunked_prefill_size = 0}); }));
    CHECK(rejects([] { validate_scheduler_args({.max_in_flight_steps = 0}); }));
}

void fifo_submit_and_complete() {
    InFlightSteps tracker;
    CHECK(tracker.step_count() == 0 && !tracker.has_in_flight("A") && tracker.submitted_end("A", 3) == 3);

    CHECK(rejects([&] { tracker.submit({1, StepKind::Prefill, {}}); }));
    CHECK(rejects([&] { tracker.submit({1, StepKind::Prefill, {{"", 0, 4, false}}}); }));
    CHECK(rejects([&] { tracker.submit({1, StepKind::Prefill, {{"A", 4, 4, false}}}); }));

    tracker.submit({10, StepKind::Prefill, {{"A", 0, 4, false}, {"B", 0, 6, true}}});
    CHECK(tracker.step_count() == 1 && tracker.has_in_flight("A") && tracker.submitted_end("A", 0) == 4);
    CHECK(tracker.has_in_flight("B") && tracker.submitted_end("B", 0) == 6);

    CHECK(rejects([&] { tracker.submit({10, StepKind::Prefill, {{"C", 0, 2, true}}}); }));
    CHECK(rejects([&] { tracker.submit({11, StepKind::Prefill, {{"A", 3, 8, true}}}); }));
    CHECK(rejects([&] { (void)tracker.complete({11, {{"A", 4, {}, false}, {"B", 6, {9}, false}}}); }));
    CHECK(rejects([&] { (void)tracker.complete({10, {{"A", 5, {}, false}, {"B", 6, {9}, false}}}); }));
    CHECK(tracker.step_count() == 1);

    const auto completed = tracker.complete({10, {{"A", 4, {}, false}, {"B", 6, {9}, false}}});
    CHECK(completed.step_id == 10 && completed.items.size() == 2);
    CHECK(completed.items[0].request_id == "A" && completed.items[0].confirmed_end == 4);
    CHECK(completed.items[1].request_id == "B" && completed.items[1].output_tokens == std::vector<TokenId>{9});
    CHECK(tracker.step_count() == 0 && !tracker.has_in_flight("A") && !tracker.has_in_flight("B"));
}

// 第 N 步 A 命中 EOS 后标记 draining，第 N+1 步自动过滤 A 的多余结果，B 正常保留。
void pipelined_eos_filters_extra_step() {
    InFlightSteps tracker;
    tracker.submit({1, StepKind::Decode, {{"A", 10, 11, true}}});
    tracker.submit({2, StepKind::Decode, {{"A", 11, 12, true}, {"B", 5, 6, true}}});
    CHECK(tracker.step_count() == 2 && tracker.submitted_end("A", 10) == 12);

    const auto step1 = tracker.complete({1, {{"A", 11, {99}, false}}});
    CHECK(step1.items.size() == 1 && step1.items[0].confirmed_end == 11);
    CHECK(tracker.has_in_flight("A") && !tracker.is_draining("A"));

    tracker.mark_draining("A");
    CHECK(tracker.is_draining("A"));
    CHECK(rejects([&] { tracker.submit({3, StepKind::Decode, {{"A", 12, 13, true}}}); }));

    const auto step2 = tracker.complete({2, {{"A", 12, {100}, false}, {"B", 6, {42}, false}}});
    CHECK(step2.items.size() == 1 && step2.items[0].request_id == "B" &&
          step2.items[0].output_tokens == std::vector<TokenId>{42});
    CHECK(tracker.step_count() == 0 && !tracker.has_in_flight("A") && !tracker.is_draining("A"));
}

// 第 N 步部分确认或失败时，自动过滤已在途的第 N+1 步，归零后允许从已确认位置续排。
void partial_confirmation_and_failure_auto_drain() {
    InFlightSteps tracker;
    tracker.submit({1, StepKind::Prefill, {{"A", 0, 8, false}}});
    tracker.submit({2, StepKind::Prefill, {{"A", 8, 16, true}}});

    const auto partial = tracker.complete({1, {{"A", 4, {}, false}}});
    CHECK(partial.items.size() == 1 && partial.items[0].confirmed_end == 4);
    CHECK(tracker.has_in_flight("A") && tracker.is_draining("A"));
    CHECK(rejects([&] { tracker.submit({3, StepKind::Prefill, {{"A", 4, 8, false}}}); }));

    CHECK(tracker.complete({2, {{"A", 16, {7}, false}}}).items.empty());
    CHECK(!tracker.has_in_flight("A") && !tracker.is_draining("A") && tracker.submitted_end("A", 4) == 4);

    tracker.submit({3, StepKind::Prefill, {{"A", 4, 12, false}}});
    tracker.submit({4, StepKind::Prefill, {{"A", 12, 16, true}}});
    const auto failed = tracker.complete({3, {{"A", 4, {}, true}}});
    CHECK(failed.items.size() == 1 && failed.items[0].failed && tracker.is_draining("A"));
    CHECK(tracker.complete({4, {{"A", 16, {8}, false}}}).items.empty() && tracker.step_count() == 0);
}

}  // namespace

int main() {
    scheduler_args_defaults_and_validation();
    fifo_submit_and_complete();
    pipelined_eos_filters_extra_step();
    partial_confirmation_and_failure_auto_drain();
    return 0;
}
