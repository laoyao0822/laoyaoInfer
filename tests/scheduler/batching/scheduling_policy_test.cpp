#include "../check.h"
#include "scheduler/request/request_io/request_io.h"
#include "scheduler/scheduler.h"

#include <array>
#include <chrono>

using namespace laoyao::infer;

namespace {

using Clock = std::chrono::steady_clock;
using Stage = GatewayRequest::Stage;

void prefill_respects_the_head_and_the_budget() {
    const auto first = Clock::time_point{};
    const auto later = first + std::chrono::seconds(1);
    ActiveRequest a({"A", {1, 2, 3, 4, 5, 6}, 8, {}, Stage::Prefill, first});
    ActiveRequest b({"B", {1, 2, 3, 4, 5}, 8, {}, Stage::Prefill, later});
    ActiveRequest c({"C", {1, 2}, 8, {}, Stage::Prefill, later});
    CHECK(a.admit(2).accepted && a.begin_prefill());
    CHECK(b.admit(0).accepted && c.admit(0).accepted);
    const std::array candidates{Candidate{b, 0, 5}, Candidate{c, 0, 2}, Candidate{a, 3, 6}};

    RequestIO io;
    const SchedulingPolicy fcfs(InstanceRole::Prefill, SchedulePolicyKind::Fcfs);
    const Scheduler maxbatch(io, {SchedulePolicyKind::FcfsMaxBatch});
    const auto contiguous = fcfs.select_batch(candidates, {3, 5});
    CHECK(contiguous.size() == 1 && &contiguous[0].request.get() == &a);
    CHECK(contiguous[0].begin == 3 && contiguous[0].end == 6);

    const auto packed = maxbatch.select_batch(candidates, {3, 5});
    CHECK(packed.size() == 2 && &packed[0].request.get() == &a && &packed[1].request.get() == &c);
    CHECK(packed[0].begin == 3 && packed[0].end == 6 && packed[1].begin == 0 && packed[1].end == 2);

    const auto head = maxbatch.select_batch(candidates, {3, 1});
    CHECK(head.size() == 1 && &head[0].request.get() == &a && head[0].begin == 3 && head[0].end == 4);
    CHECK(maxbatch.select_batch(candidates, {1, 10}).size() == 1);
    CHECK(fcfs.select_batch(candidates, {0, 10}).empty());
    CHECK(maxbatch.select_batch(candidates, {3, 0}).empty());
    CHECK(a.confirmed_kv_tokens() == 2);
}

void decode_uses_one_position_per_request() {
    const auto tied = Clock::time_point{};
    ActiveRequest a({"A", {1, 2}, 8, {}, Stage::Decode, tied});
    ActiveRequest b({"B", {3}, 8, {}, Stage::Decode, tied});
    ActiveRequest c({"C", {4}, 8, {}, Stage::Decode, tied + std::chrono::seconds(1)});
    CHECK(a.admit(2).accepted && a.begin_decode());
    CHECK(b.admit(1).accepted && b.begin_decode());
    CHECK(c.admit(1).accepted && c.begin_decode());
    const std::array candidates{Candidate{c, 1, 4}, Candidate{b, 1, 4}, Candidate{a, 3, 6}};
    RequestIO io;
    for (auto kind : {SchedulePolicyKind::Fcfs, SchedulePolicyKind::FcfsMaxBatch}) {
        const Scheduler scheduler(io, {kind}, InstanceRole::Decode);
        const auto batch = scheduler.select_batch(candidates, {2, 2});
        CHECK(batch.size() == 2 && &batch[0].request.get() == &b && &batch[1].request.get() == &a);
        CHECK(batch[0].begin == 1 && batch[0].end == 2 && batch[1].begin == 3 && batch[1].end == 4);
    }
}

}  // namespace

int main() {
    prefill_respects_the_head_and_the_budget();
    decode_uses_one_position_per_request();
}
