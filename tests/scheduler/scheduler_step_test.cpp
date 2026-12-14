#include "check.h"
#include "kv_manager/kv_manager.h"
#include "scheduler/request/request_io/request_io.h"
#include "scheduler/scheduler.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <vector>

using namespace laoyao::infer;

namespace {

using Clock = std::chrono::steady_clock;
using Stage = GatewayRequest::Stage;

GatewayRequest make_request(std::string id, std::vector<TokenId> prompt, std::size_t max_new,
                            std::vector<TokenId> eos = {}, Stage stage = Stage::Prefill, int offset_sec = 0) {
    return {std::move(id), std::move(prompt), max_new, std::move(eos), stage,
            Clock::time_point{} + std::chrono::seconds(offset_sec)};
}

// 用一条种子请求在 KVManager 中预热前缀缓存并释放请求引用。
void seed_prefix(KVManager& kv, std::string id, std::span<const TokenId> prompt) {
    const std::array reqs{KVManager::Request{id, prompt}};
    (void)kv.exchange(reqs);
    CHECK(kv.prepare(std::array{KVManager::StepRequest{id, 0, prompt.size()}}).admitted == 1);
    kv.confirm(id, prompt);
    (void)kv.exchange({}, {}, std::array{id});
}

void chunked_prefill_publish_and_handoff_lifecycle() {
    KVManager kv({.page_size = 4, .cache_namespace = "prefill", .groups = {CacheGroup::full()}, .pool_sizes = {4}});
    RequestIO io;
    SchedulerArgs args{.max_batch_size = 4, .max_batch_tokens = 8, .chunked_prefill_size = 4, .max_in_flight_steps = 1};
    Scheduler scheduler(io, args, InstanceRole::Prefill, &kv);

    CHECK(io.try_submit(make_request("A", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, 4)));

    // Chunk 1: [0, 4)，中间块不采样，首次入批携带 new_requests，领 1 页。
    const auto p1 = scheduler.step();
    CHECK(p1 && p1->kind == StepKind::Prefill && p1->items.size() == 1);
    CHECK(p1->items[0] == (ScheduledItem{"A", 0, 4, false}));
    CHECK(p1->new_requests.size() == 1 && p1->new_requests[0].request_id == "A" && p1->finished_request_ids.empty());
    CHECK(kv.capacities()[0].free == 3);
    scheduler.apply_result({p1->step_id, {{"A", 4, {}, false}}});
    CHECK(io.take_outputs().empty());
    CHECK(kv.search(std::array{KVManager::Request{"q", std::array<TokenId, 4>{1, 2, 3, 4}}})[0].ready_tokens == 4);

    // Chunk 2: [4, 8)，续块不再重发 new_requests，中间块不采样，再领 1 页。
    const auto p2 = scheduler.step();
    CHECK(p2 && p2->items.size() == 1 && p2->items[0] == (ScheduledItem{"A", 4, 8, false}) && p2->new_requests.empty());
    CHECK(kv.capacities()[0].free == 2);
    scheduler.apply_result({p2->step_id, {{"A", 8, {}, false}}});
    CHECK(io.take_outputs().empty());

    // Chunk 3: [8, 10)，末块采样首 token，再领 1 张半页尾页。
    const auto p3 = scheduler.step();
    CHECK(p3 && p3->items.size() == 1 && p3->items[0] == (ScheduledItem{"A", 8, 10, true}));
    CHECK(kv.capacities()[0].free == 1);
    scheduler.apply_result({p3->step_id, {{"A", 10, {20}, false}}});
    const auto first = io.take_outputs();
    CHECK(first.size() == 1 && first[0].request_id == "A" && first[0].new_token_ids == std::vector<TokenId>{20} &&
          !first[0].finish_reason && !first[0].handoff_complete);

    // 下一轮完成 P 侧交接并释放请求：未发布尾页立刻回到 free（共 2 页空闲，2 页在前缀缓存）。
    CHECK(!scheduler.step().has_value());
    const auto handoff = io.take_outputs();
    CHECK(handoff.size() == 1 && handoff[0].request_id == "A" && handoff[0].handoff_complete &&
          !handoff[0].finish_reason);
    CHECK(kv.find_request("A") == nullptr && kv.capacities()[0].free == 2);
    CHECK(scheduler.take_finished_request_ids() == (std::vector<std::string>{"A"}));
    CHECK(scheduler.take_finished_request_ids().empty());
}

// 验证 max_batch_tokens 只计 uncached token，且后续请求动态截短吃满预算并跨非页对齐续块发布。
void dynamic_chunking_fills_uncached_token_budget() {
    KVManager kv({.page_size = 4, .cache_namespace = "dyn", .groups = {CacheGroup::full()}, .pool_sizes = {6}});
    seed_prefix(kv, "seed", std::array<TokenId, 4>{1, 2, 3, 4});
    CHECK(kv.capacities()[0].free == 5);

    RequestIO io;
    SchedulerArgs args{.max_batch_size = 4, .max_batch_tokens = 6, .chunked_prefill_size = 6, .max_in_flight_steps = 1};
    Scheduler scheduler(io, args, InstanceRole::Prefill, &kv);

    // A 命中前 4 个 token，只剩 3 个 uncached token [4, 7)；B 有 6 个 uncached token [0, 6)。
    CHECK(io.try_submit(make_request("A", {1, 2, 3, 4, 5, 6, 7}, 4, {}, Stage::Prefill, 0)));
    CHECK(io.try_submit(make_request("B", {10, 11, 12, 13, 14, 15}, 4, {}, Stage::Prefill, 1)));

    // Step 1 预算 6：A 占 [4, 7) 末块采样，B 动态截短为 [0, 3) 中间块不采样，各领 1 页。
    const auto p1 = scheduler.step();
    CHECK(p1 && p1->items.size() == 2);
    CHECK(p1->items[0] == (ScheduledItem{"A", 4, 7, true}));
    CHECK(p1->items[1] == (ScheduledItem{"B", 0, 3, false}));
    CHECK(kv.capacities()[0].free == 3);
    scheduler.apply_result({p1->step_id, {{"A", 7, {99}, false}, {"B", 3, {}, false}}});
    const auto out1 = io.take_outputs();
    CHECK(out1.size() == 1 && out1[0].request_id == "A" && out1[0].new_token_ids == std::vector<TokenId>{99});
    CHECK(kv.search(std::array{KVManager::Request{"q", std::array<TokenId, 4>{10, 11, 12, 13}}})[0].ready_tokens == 0);

    // Step 2：A 交接释放（回收 1 张未满尾页），B 从非页对齐位置续排 [3, 6)（复用页 0，新领页 1），末块采样。
    const auto p2 = scheduler.step();
    CHECK(kv.find_request("A") == nullptr && kv.capacities()[0].free == 3);
    CHECK(p2 && p2->items.size() == 1 && p2->items[0] == (ScheduledItem{"B", 3, 6, true}));
    scheduler.apply_result({p2->step_id, {{"B", 6, {88}, false}}});
    const auto out2 = io.take_outputs();
    CHECK(out2.size() == 2 && out2[0].request_id == "A" && out2[0].handoff_complete);
    CHECK(out2[1].request_id == "B" && out2[1].new_token_ids == std::vector<TokenId>{88});
    // B 跨过位置 4 后，页 0 [0, 4) 自动发布进前缀缓存。
    CHECK(kv.search(std::array{KVManager::Request{"q", std::array<TokenId, 4>{10, 11, 12, 13}}})[0].ready_tokens == 4);
}

void prefill_full_prefix_hit_keeps_last_token_for_sampling() {
    KVManager kv({.page_size = 4, .cache_namespace = "hit", .groups = {CacheGroup::full()}, .pool_sizes = {3}});
    const std::vector<TokenId> prompt{1, 2, 3, 4, 5, 6, 7, 8};
    seed_prefix(kv, "seed", prompt);
    CHECK(kv.capacities()[0].free == 1);

    RequestIO io;
    Scheduler scheduler(io, {}, InstanceRole::Prefill, &kv);
    CHECK(io.try_submit(make_request("B", prompt, 4)));

    // 100% 命中前 8 个 token：保留末 token [7, 8) 采样首 token，零新页分配。
    const auto plan = scheduler.step();
    CHECK(plan && plan->items.size() == 1 && plan->items[0] == (ScheduledItem{"B", 7, 8, true}));
    CHECK(kv.capacities()[0].free == 1);

    scheduler.apply_result({plan->step_id, {{"B", 8, {30}, false}}});
    const auto out = io.take_outputs();
    CHECK(out.size() == 1 && out[0].new_token_ids == std::vector<TokenId>{30});

    CHECK(!scheduler.step().has_value());
    const auto done = io.take_outputs();
    CHECK(done.size() == 1 && done[0].handoff_complete && kv.find_request("B") == nullptr);
    CHECK(kv.capacities()[0].free == 1);
}

// 复现双步重叠 Decode：第 N 步 A 命中 EOS，第 N+1 步 A 多余输出被过滤、B 正常产出，在途归零后 A 释放显存。
void pipelined_decode_overlap_and_eos_draining() {
    KVManager kv({.page_size = 4, .cache_namespace = "decode", .groups = {CacheGroup::full()}, .pool_sizes = {6}});
    const std::vector<TokenId> prompt_a{1, 2, 3, 4};
    const std::vector<TokenId> prompt_b{5, 6, 7, 8};
    seed_prefix(kv, "seed_a", prompt_a);
    seed_prefix(kv, "seed_b", prompt_b);
    CHECK(kv.capacities()[0].free == 4);

    RequestIO io;
    SchedulerArgs args{.max_batch_size = 4, .max_batch_tokens = 8, .chunked_prefill_size = 4, .max_in_flight_steps = 2};
    Scheduler scheduler(io, args, InstanceRole::Decode, &kv);

    CHECK(io.try_submit(make_request("A", prompt_a, 4, {99}, Stage::Decode, 0)));
    const auto step1 = scheduler.step();
    CHECK(step1 && step1->kind == StepKind::Decode && step1->items.size() == 1);
    CHECK(step1->items[0] == (ScheduledItem{"A", 4, 5, true}));
    CHECK(kv.capacities()[0].free == 3);  // A 新领第 2 页作为尾页。

    // Step 1 仍在途时收到 B，双步流水线将 A [5, 6) 与 B [4, 5) 编入 Step 2。
    CHECK(io.try_submit(make_request("B", prompt_b, 4, {99}, Stage::Decode, 1)));
    const auto step2 = scheduler.step();
    CHECK(step2 && step2->items.size() == 2);
    CHECK(step2->items[0] == (ScheduledItem{"A", 5, 6, true}));
    CHECK(step2->items[1] == (ScheduledItem{"B", 4, 5, true}));
    CHECK(kv.capacities()[0].free == 2);  // A 留在页 1 不新分配，B 领页 1。

    // 已达 max_in_flight_steps = 2，不继续超发。
    CHECK(!scheduler.step().has_value());

    // Step 1 回包：A 命中 EOS 99 并标记 draining；但 Step 2 仍在途，A 尚未释放。
    scheduler.apply_result({step1->step_id, {{"A", 5, {99}, false}}});
    const auto out1 = io.take_outputs();
    CHECK(out1.size() == 1 && out1[0].request_id == "A" && out1[0].new_token_ids == std::vector<TokenId>{99} &&
          out1[0].finish_reason == FinishReason::Eos);
    CHECK(kv.find_request("A") != nullptr && kv.capacities()[0].free == 2);

    // Step 2 回包：A 的额外输出 100 被丢弃，只交付 B 的输出 42。
    scheduler.apply_result({step2->step_id, {{"A", 6, {100}, false}, {"B", 5, {42}, false}}});
    const auto out2 = io.take_outputs();
    CHECK(out2.size() == 1 && out2[0].request_id == "B" && out2[0].new_token_ids == std::vector<TokenId>{42} &&
          !out2[0].finish_reason);

    // 下一轮：A 在途已归零，释放 A 的尾页（free 回到 3），在 step3 中捎带 finished_request_ids={"A"} 并继续调度 B [5, 6)。
    const auto step3 = scheduler.step();
    CHECK(kv.find_request("A") == nullptr && kv.capacities()[0].free == 3);
    CHECK(step3 && step3->items.size() == 1 && step3->items[0] == (ScheduledItem{"B", 5, 6, true}));
    CHECK(step3->finished_request_ids == (std::vector<std::string>{"A"}));
}

void mid_flight_cancellation_waits_for_drain_before_releasing_kv() {
    KVManager kv({.page_size = 4, .cache_namespace = "cancel", .groups = {CacheGroup::full()}, .pool_sizes = {4}});
    RequestIO io;
    SchedulerArgs args{.max_batch_size = 4, .max_batch_tokens = 8, .chunked_prefill_size = 4, .max_in_flight_steps = 2};
    Scheduler scheduler(io, args, InstanceRole::Prefill, &kv);

    CHECK(io.try_submit(make_request("A", {1, 2, 3, 4, 5, 6, 7, 8}, 4)));
    const auto p1 = scheduler.step();
    CHECK(p1 && p1->items[0] == (ScheduledItem{"A", 0, 4, false}));
    CHECK(kv.capacities()[0].free == 3);

    // 在途期间取消：不再排入 chunk 2，且在途步未归零前绝不释放 A 的物理页。
    CHECK(io.try_cancel({"A"}));
    CHECK(!scheduler.step().has_value());
    CHECK(kv.find_request("A") != nullptr && kv.capacities()[0].free == 3);
    CHECK(io.take_outputs().empty());

    // Step 1 回包后在途归零：下一轮发 Cancelled 输出并释放请求。
    scheduler.apply_result({p1->step_id, {{"A", 4, {}, false}}});
    CHECK(!scheduler.step().has_value());
    const auto out = io.take_outputs();
    CHECK(out.size() == 1 && out[0].request_id == "A" && out[0].finish_reason == FinishReason::Cancelled);
    CHECK(kv.find_request("A") == nullptr);
}

void oom_stops_batching_in_fcfs_order() {
    // 总容量 2 页：A 占 1 页，B 需 2 页放不下，直接结束本轮选批，不越队选 C。
    KVManager kv({.page_size = 4, .cache_namespace = "oom", .groups = {CacheGroup::full()}, .pool_sizes = {2}});
    RequestIO io;
    SchedulerArgs args{.max_batch_size = 4, .max_batch_tokens = 16, .chunked_prefill_size = 16, .max_in_flight_steps = 1};
    Scheduler scheduler(io, args, InstanceRole::Prefill, &kv);
    CHECK(io.try_submit(make_request("A", {1, 2, 3, 4}, 2, {}, Stage::Prefill, 0)));
    CHECK(io.try_submit(make_request("B", {11, 12, 13, 14, 15, 16, 17, 18}, 2, {}, Stage::Prefill, 1)));
    CHECK(io.try_submit(make_request("C", {21, 22, 23, 24}, 2, {}, Stage::Prefill, 2)));
    const auto plan = scheduler.step();
    CHECK(plan && plan->items.size() == 1 && plan->items[0].request_id == "A");
    CHECK(kv.capacities()[0].free == 1);

    // 队首显存不足时返回空批且不泄漏显存页。
    KVManager tight({.page_size = 4, .cache_namespace = "tight", .groups = {CacheGroup::full()}, .pool_sizes = {1}});
    RequestIO tight_io;
    Scheduler tight_scheduler(tight_io, {}, InstanceRole::Prefill, &tight);
    CHECK(tight_io.try_submit(make_request("Big", {1, 2, 3, 4, 5, 6, 7, 8}, 2, {}, Stage::Prefill, 0)));
    CHECK(tight_io.try_submit(make_request("Small", {9, 10, 11, 12}, 2, {}, Stage::Prefill, 1)));
    CHECK(!tight_scheduler.step().has_value());
    CHECK(tight.capacities()[0].free == 1);
}

void partial_confirmation_drains_resumes_and_failure_cleans_up() {
    KVManager kv({.page_size = 4, .cache_namespace = "partial", .groups = {CacheGroup::full()}, .pool_sizes = {4}});
    RequestIO io;
    SchedulerArgs args{.max_batch_size = 4, .max_batch_tokens = 8, .chunked_prefill_size = 4, .max_in_flight_steps = 2};
    Scheduler scheduler(io, args, InstanceRole::Prefill, &kv);

    CHECK(io.try_submit(make_request("A", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 4)));
    const auto p1 = scheduler.step();
    const auto p2 = scheduler.step();
    CHECK(p1 && p1->items[0] == (ScheduledItem{"A", 0, 4, false}));
    CHECK(p2 && p2->items[0] == (ScheduledItem{"A", 4, 8, false}));

    // Step 1 只部分确认到 2（< 4）：Step 2 自动进入 draining，归零前不新排程。
    scheduler.apply_result({p1->step_id, {{"A", 2, {}, false}}});
    CHECK(!scheduler.step().has_value());
    scheduler.apply_result({p2->step_id, {{"A", 8, {}, false}}});

    // Step 2 丢弃归零后，从实际已确认位置 2 续排 [2, 6)。
    const auto p3 = scheduler.step();
    CHECK(p3 && p3->items.size() == 1 && p3->items[0] == (ScheduledItem{"A", 2, 6, false}));

    // Step 3 执行失败：发出 Error 终态输出，下一轮释放全部物理页归零。
    scheduler.apply_result({p3->step_id, {{"A", 2, {}, true}}});
    const auto err = io.take_outputs();
    CHECK(err.size() == 1 && err[0].request_id == "A" && err[0].finish_reason == FinishReason::Error);
    CHECK(!scheduler.step().has_value());
    CHECK(kv.find_request("A") == nullptr && kv.capacities()[0].free == 4);
}

void hybrid_role_prefill_first_transitions_to_decode_and_batches() {
    KVManager kv({.page_size = 4, .cache_namespace = "hybrid", .groups = {CacheGroup::full()}, .pool_sizes = {8}});
    RequestIO io;
    SchedulerArgs args{.max_batch_size = 4, .max_batch_tokens = 8, .chunked_prefill_size = 4, .max_in_flight_steps = 2};
    Scheduler scheduler(io, args, InstanceRole::Hybrid, &kv);

    // 1. A(8 tok, max_new=4) 两块 Chunked Prefill 双步重叠提交；末块未回包前不重复排程或提前 Decode。
    CHECK(io.try_submit(make_request("A", {1, 2, 3, 4, 5, 6, 7, 8}, 4, {99}, Stage::Prefill, 0)));
    const auto p1 = scheduler.step();
    const auto p2 = scheduler.step();
    CHECK(p1 && p1->kind == StepKind::Prefill && p1->new_requests.size() == 1 &&
          p1->items[0] == (ScheduledItem{"A", 0, 4, false}));
    CHECK(p2 && p2->kind == StepKind::Prefill && p2->new_requests.empty() &&
          p2->items[0] == (ScheduledItem{"A", 4, 8, true}));

    scheduler.apply_result({p1->step_id, {{"A", 4, {}, false}}});
    CHECK(!scheduler.step().has_value());  // 末块 p2 仍在途，等待首 token 与停止判定。

    // 2. 末块回包产出首 token 10（无 handoff、无 finish_reason）；下一轮原地转 Decode，不进 new_requests。
    scheduler.apply_result({p2->step_id, {{"A", 8, {10}, false}}});
    const auto out_p2 = io.take_outputs();
    CHECK(out_p2.size() == 1 && out_p2[0].request_id == "A" && out_p2[0].new_token_ids == std::vector<TokenId>{10} &&
          !out_p2[0].handoff_complete && !out_p2[0].finish_reason);

    const auto d1 = scheduler.step();
    CHECK(d1 && d1->kind == StepKind::Decode && d1->new_requests.empty() &&
          d1->items[0] == (ScheduledItem{"A", 8, 9, true}));

    // 3. d1(Decode A) 在途时新请求 B(4 tok, max_new=2) 到达 -> Prefill-First 插队发 Prefill(B) 与 d1 重叠。
    CHECK(io.try_submit(make_request("B", {11, 12, 13, 14}, 2, {99}, Stage::Prefill, 1)));
    const auto p_b = scheduler.step();
    CHECK(p_b && p_b->kind == StepKind::Prefill && p_b->new_requests.size() == 1 &&
          p_b->items[0] == (ScheduledItem{"B", 0, 4, true}));

    scheduler.apply_result({d1->step_id, {{"A", 9, {11}, false}}});
    scheduler.apply_result({p_b->step_id, {{"B", 4, {20}, false}}});
    const auto out_mid = io.take_outputs();
    CHECK(out_mid.size() == 2 && out_mid[0].request_id == "A" && out_mid[1].request_id == "B" &&
          !out_mid[1].handoff_complete);

    // 4. B 原地转 Decode 与 A 合批（bs=2）；因 B max_new=2 且已产 1 token，下一步双步重叠不得多余预提交 B！
    const auto d2 = scheduler.step();
    CHECK(d2 && d2->kind == StepKind::Decode && d2->items.size() == 2 &&
          d2->items[0] == (ScheduledItem{"A", 9, 10, true}) && d2->items[1] == (ScheduledItem{"B", 4, 5, true}));
    const auto d3 = scheduler.step();
    CHECK(d3 && d3->kind == StepKind::Decode && d3->items.size() == 1 &&
          d3->items[0] == (ScheduledItem{"A", 10, 11, true}));

    // 5. d2/d3 回包：B 满 2 token、A 满 4 token 均以 Length 结束；下一轮回收未满尾页，已满 3 页留前缀缓存。
    scheduler.apply_result({d2->step_id, {{"A", 10, {12}, false}, {"B", 5, {21}, false}}});
    scheduler.apply_result({d3->step_id, {{"A", 11, {13}, false}}});
    const auto out_end = io.take_outputs();
    CHECK(out_end.size() == 3);
    CHECK(out_end[1].request_id == "B" && out_end[1].finish_reason == FinishReason::Length);
    CHECK(out_end[2].request_id == "A" && out_end[2].finish_reason == FinishReason::Length);
    CHECK(!scheduler.step().has_value());
    CHECK(kv.find_request("A") == nullptr && kv.find_request("B") == nullptr && kv.capacities()[0].free == 5);
    CHECK(scheduler.take_finished_request_ids() == (std::vector<std::string>{"A", "B"}));
}

// 验证 WAITING 延迟原子准入（显存不足零 pin 泄漏且计入 waiting_requests）、Hybrid 满池 Prefill 排队自动转 Decode 不死锁、
// 以及 KDA 精确对齐同前缀保留末 token 防止重复折叠。
void waiting_delayed_admission_and_hybrid_full_pool_runs_decode() {
    KVManager kv({
        .page_size = 4,
        .cache_namespace = "hybrid-kda",
        .groups = {CacheGroup::full(), CacheGroup::kda(8, DecodeSnapshotMode::LatestOnly, 4)},
        .pool_sizes = {32, 2},  // KDA 仅 2 槽，最多 2 条并发
        .group_pools = {{0}, {1}},
    });
    RequestIO io;
    SchedulerArgs args{.max_batch_size = 4, .max_batch_tokens = 32, .chunked_prefill_size = 32, .max_in_flight_steps = 1};
    Scheduler scheduler(io, args, InstanceRole::Hybrid, &kv);

    const std::vector<TokenId> pa{1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<TokenId> pb{11, 12, 13, 14, 15, 16, 17, 18};
    const std::vector<TokenId> pc{1, 2, 3, 4, 5, 6, 7, 8, 99, 100};
    CHECK(io.try_submit(make_request("A", pa, 2, {999}, Stage::Prefill, 0)));
    CHECK(io.try_submit(make_request("B", pb, 3, {999}, Stage::Prefill, 1)));
    CHECK(io.try_submit(make_request("C", pc, 2, {999}, Stage::Prefill, 2)));

    // Step 1：A/B 拿走全部 2 个 KDA 槽进入 Prefill；C 因 KDA 池满留在 WAITING（零 RequestKV、waiting_requests==1）。
    const auto p1 = scheduler.step();
    CHECK(p1 && p1->kind == StepKind::Prefill && p1->items.size() == 2);
    CHECK(p1->items[0].request_id == "A" && p1->items[1].request_id == "B");
    CHECK(kv.find_request("C") == nullptr && scheduler.load().waiting_requests == 1);
    scheduler.apply_result({p1->step_id, {{"A", 8, {50}, false}, {"B", 8, {60}, false}}});

    // Step 2：A/B 原地转 Decode 仍占 2/2 KDA 槽；C 仍在 WAITING，Hybrid 尝试 Prefill 放行 0 条后必须自动转排 Decode！
    const auto d1 = scheduler.step();
    CHECK(d1 && d1->kind == StepKind::Decode && d1->items.size() == 2);
    CHECK(kv.find_request("C") == nullptr && scheduler.load().waiting_requests == 1);
    // A 产第 2 个 token（达 max_new=2，is_terminal=true）精确在 9 结束（注意之前 A 的 Prefill 8 因满池跳过导出）。
    scheduler.apply_result({d1->step_id, {{"A", 9, {51}, false}, {"B", 9, {61}, false}}});

    // Step 3：A 退场释放 1 个 KDA 槽 -> C 立刻从 WAITING 放行进入 Prefill！
    const auto p2 = scheduler.step();
    CHECK(p2 && p2->kind == StepKind::Prefill && p2->items.size() == 1 && p2->items[0].request_id == "C");
    CHECK(p2->items[0].begin == 0 && p2->items[0].end == 10);
    CHECK(kv.find_request("A") == nullptr && scheduler.load().waiting_requests == 0);
    // 此时 KDA 池有 2 槽（B 占 1、C 占 1），free == 0，C 正常推进。
    scheduler.apply_result({p2->step_id, {{"C", 10, {70}, false}}});

    // 释放 B/C 后再验证：Prefill 导出 8-token 快照，同长 8-token 重复 prompt 不复用 8（防止重复折叠末 token），
    // 而 10-token prompt 命中 8 并从 [8, 10) 续算！
    const auto d2 = scheduler.step();
    CHECK(d2 && d2->kind == StepKind::Decode && d2->items.size() == 2);
    scheduler.apply_result({d2->step_id, {{"B", 10, {62}, false}, {"C", 11, {71}, false}}});
    CHECK(!scheduler.step().has_value());
    CHECK(kv.capacities()[1].free == 2);

    CHECK(io.try_submit(make_request("D", pc, 1, {}, Stage::Prefill, 3)));
    const auto pd = scheduler.step();
    CHECK(pd && pd->items.size() == 1 && pd->items[0] == (ScheduledItem{"D", 0, 10, true}));
    CHECK(kv.find_request("D")->groups[1].step_export(0, 10).checkpoint_pos == 8);
    scheduler.apply_result({pd->step_id, {{"D", 10, {72}, false}}});
    CHECK(!scheduler.step().has_value());

    // 恰好 8 token（与 KDA 检查点相等）：prefill_match_limit(8)==7 -> 从 0 干净计算，不复用 restore_end=8。
    CHECK(io.try_submit(make_request("E_exact8", pa, 1, {}, Stage::Prefill, 4)));
    const auto pe = scheduler.step();
    CHECK(pe && pe->items.size() == 1 && pe->items[0] == (ScheduledItem{"E_exact8", 0, 8, true}));
    scheduler.apply_result({pe->step_id, {{"E_exact8", 8, {73}, false}}});
    CHECK(!scheduler.step().has_value());

    // 10 token（严格长于 8）：精准命中 8-token KDA+MLA 快照，只算 [8, 10)！
    CHECK(io.try_submit(make_request("F_hit8", pc, 1, {}, Stage::Prefill, 5)));
    const auto pf = scheduler.step();
    CHECK(pf && pf->items.size() == 1 && pf->items[0] == (ScheduledItem{"F_hit8", 8, 10, true}));
    CHECK(!kv.find_request("F_hit8")->groups[1].restore_from().empty());
}

void mtp_decode_bounded_overlap_swa_lookahead_and_kda_checkpoint() {
    // K=3（单步 Decode 上界 Q=4）、page_size=4、KDA interval=8（MTP 模式）、SWA window=8 + extra=3。
    KVManager kv({
        .page_size = 4,
        .cache_namespace = "mtp-overlap",
        .groups = {CacheGroup::full(), CacheGroup::kda(8, DecodeSnapshotMode::LatestOnly, 4, true),
                   CacheGroup::swa(8, /*extra_query_tokens=*/3)},
        .pool_sizes = {32, 8, 32},
        .group_pools = {{0}, {1}, {2}},
    });
    RequestIO io;
    SchedulerArgs args{.max_batch_size = 2, .max_batch_tokens = 6, .chunked_prefill_size = 6, .max_in_flight_steps = 2};
    Scheduler scheduler(io, args, InstanceRole::Hybrid, &kv, nullptr, 1, false, nullptr, /*num_speculative_tokens=*/3);

    // 1) A(prompt=4, max_new=16, eos=99) Prefill -> 输出首 token 10，进入 Decode（max_end = 4 + 15 = 19）。
    CHECK(io.try_submit(make_request("A", {1, 2, 3, 4}, 16, {99}, Stage::Prefill, 0)));
    const auto p0 = scheduler.step();
    CHECK(p0 && p0->kind == StepKind::Prefill && p0->items[0] == (ScheduledItem{"A", 0, 4, true}));
    scheduler.apply_result({p0->step_id, {{"A", 4, {10}, false}}});
    (void)io.take_outputs();

    // 2) 双步重叠 Decode：Step 1 [4, 8) 触达 KDA 边界 8（挂持久 pending_decode_ckpt@8），Step 2 [8, 12) 不重复配槽。
    //    SWA 备槽上界为 target + 3 = 11 -> 3 页（0..2），Step 2 target + 3 = 15 -> 4 页（0..3）。
    const auto d1 = scheduler.step();
    CHECK(d1 && d1->kind == StepKind::Decode && d1->items[0] == (ScheduledItem{"A", 4, 8, true}));
    CHECK(kv.find_request("A")->groups[1].step_export(4, 8).checkpoint_pos == 8);
    CHECK(kv.find_request("A")->groups[2].slot_count() == 3);

    const auto d2 = scheduler.step();
    CHECK(d2 && d2->kind == StepKind::Decode && d2->items[0] == (ScheduledItem{"A", 8, 12, true}));
    CHECK(kv.find_request("A")->groups[2].slot_count() == 4);

    // 3) Step 1 仅部分接受 2 token（4->6，未达 8）：不触发 draining，Step 3 有界起点收回为 6 + 1*4 = 10 -> [10, 14)！
    scheduler.apply_result({d1->step_id, {{"A", 6, {11, 12}, false}}});
    CHECK(kv.find_request("A")->groups[1].step_export(8, 12).checkpoint_pos == 8);  // 仍等待 Step 2 跨过 8
    const auto d3 = scheduler.step();
    CHECK(d3 && d3->kind == StepKind::Decode && d3->items[0] == (ScheduledItem{"A", 10, 14, true}));

    // 4) Step 2 接受 3 token（6->9，跨过 8）：未被丢弃！发布精确的 KDA@8 快照，并清空 pending；
    //    同时验证 max_batch_tokens=6 时不半截截断 Decode 候选（只放 1 条 4-token 请求）。
    scheduler.apply_result({d2->step_id, {{"A", 9, {13, 14, 15}, false}}});
    CHECK(kv.find_request("A")->groups[1].step_export(10, 14).checkpoint_pos == 0);
    const std::vector<TokenId> prefix8{1, 2, 3, 4, 10, 11, 12, 13};
    CHECK(kv.search(std::array{KVManager::Request{"q8", prefix8}})[0].ready_tokens == 8);

    // 5) Step 3 接受 4 token（9->13），其中第 2 个 token 是 EOS 99：ActiveRequest 截断到 EOS 并标记 draining，
    //    后续退场释放全部物理页零泄漏。
    scheduler.apply_result({d3->step_id, {{"A", 13, {16, 99, 17, 18}, false}}});
    const auto outs = io.take_outputs();
    CHECK(!outs.empty() && outs.back().finish_reason == FinishReason::Eos &&
          outs.back().new_token_ids == (std::vector<TokenId>{16, 99}));
    CHECK(!scheduler.step().has_value());
    const auto caps = kv.capacities(/*include_reclaimable=*/true);
    CHECK(kv.find_request("A") == nullptr && caps[0].free == 32 && caps[1].free == 8 && caps[2].free == 32);
    CHECK(kv.capacities()[1].free == 7);  // KDA@8 快照以 pins==0 留存缓存，无任何泄漏
}

void decode_page_watermark_skip_and_proactive_lookahead_prealloc() {
    // 1) 页内跳过 prepare/confirm，感知下步溢页时提前 1 步预备下一页，并在页末触发发布与 SWA 裁剪。
    KVManager kv({
        .page_size = 4,
        .cache_namespace = "sched-page-watermark",
        .groups = {CacheGroup::full(), CacheGroup::swa(4)},
        .pool_sizes = {8, 8},
        .group_pools = {{0}, {1}},
    });
    RequestIO io;
    SchedulerArgs args{.max_batch_size = 2, .max_batch_tokens = 8, .chunked_prefill_size = 8, .max_in_flight_steps = 1};
    Scheduler scheduler(io, args, InstanceRole::Hybrid, &kv);

    CHECK(io.try_submit(make_request("A", {1, 2, 3, 4}, 8, {99}, Stage::Prefill, 0)));
    const auto p0 = scheduler.step();
    CHECK(p0 && p0->kind == StepKind::Prefill);
    scheduler.apply_result({p0->step_id, {{"A", 4, {10}, false}}});
    const auto* rkv = kv.find_request("A");
    CHECK(rkv && rkv->confirmed_tokens == 4 && rkv->groups[0].slot_count() == 1 && rkv->groups[1].slot_count() == 1);

    // Decode Step 1 [4, 5)：首步 Decode 走必选准入，分配第 1 页 [4, 8)；回包 5 仍在页内 -> 跳过 confirm_kv。
    const auto d1 = scheduler.step();
    CHECK(d1 && d1->kind == StepKind::Decode && d1->items[0] == (ScheduledItem{"A", 4, 5, true}));
    CHECK(rkv->groups[0].slot_count() == 2 && rkv->groups[1].slot_count() == 2);
    const auto v_page1 = rkv->version;
    scheduler.apply_result({d1->step_id, {{"A", 5, {11}, false}}});
    CHECK(rkv->confirmed_tokens == 4 && rkv->version == v_page1);

    // Decode Step 2 [5, 6) & Step 3 [6, 7)：本步与下步均在页 1 内 -> 零 KVManager 交互。
    const auto d2 = scheduler.step();
    CHECK(d2 && d2->items[0] == (ScheduledItem{"A", 5, 6, true}) && rkv->version == v_page1);
    scheduler.apply_result({d2->step_id, {{"A", 6, {12}, false}}});
    CHECK(rkv->confirmed_tokens == 4 && rkv->version == v_page1);

    const auto d3 = scheduler.step();
    CHECK(d3 && d3->items[0] == (ScheduledItem{"A", 6, 7, true}) && rkv->version == v_page1);
    scheduler.apply_result({d3->step_id, {{"A", 7, {13}, false}}});
    CHECK(rkv->confirmed_tokens == 4 && rkv->version == v_page1);

    // Decode Step 4 [7, 8)：下步 [8, 9) 将溢页 -> 提前 1 步预备第 2 页 [8, 12)；回包 8 跨整页 -> 触发 confirm 发布并裁剪 SWA 页 0。
    const auto d4 = scheduler.step();
    CHECK(d4 && d4->items[0] == (ScheduledItem{"A", 7, 8, true}));
    CHECK(rkv->groups[0].slot_count() == 3 && rkv->groups[1].slot_count() == 3 && rkv->version > v_page1);
    scheduler.apply_result({d4->step_id, {{"A", 8, {14}, false}}});
    CHECK(rkv->confirmed_tokens == 8 && rkv->groups[1].slot_base() == 1 && rkv->groups[1].slot_count() == 2);
    const std::vector<TokenId> seq8{1, 2, 3, 4, 10, 11, 12, 13};
    CHECK(kv.search(std::array{KVManager::Request{"q8", seq8}})[0].ready_tokens == 8);

    // Decode Step 5 [8, 9)：第 2 页已在 Step 4 预备好 -> 零 prepare 交互，version 不变；EOS 终态退场释放全部页。
    const auto v_page2 = rkv->version;
    const auto d5 = scheduler.step();
    CHECK(d5 && d5->items[0] == (ScheduledItem{"A", 8, 9, true}) && rkv->version == v_page2);
    scheduler.apply_result({d5->step_id, {{"A", 9, {99}, false}}});
    CHECK(!scheduler.step().has_value());
    CHECK(kv.find_request("A") == nullptr && kv.capacities(/*include_reclaimable=*/true)[0].free == 8);

    // 2) 池满时提前预备为 best-effort：绝不误拒本步仍在已分配页内的请求（零假 OOM）。
    KVManager tight_kv({
        .page_size = 4,
        .cache_namespace = "sched-lookahead-tight",
        .groups = {CacheGroup::full()},
        .pool_sizes = {2},
        .group_pools = {{0}},
    });
    RequestIO tight_io;
    Scheduler tight_sched(tight_io, args, InstanceRole::Hybrid, &tight_kv);
    CHECK(tight_io.try_submit(make_request("B", {1, 2, 3, 4}, 8, {99}, Stage::Prefill, 0)));
    const auto bp0 = tight_sched.step();
    CHECK(bp0.has_value());
    tight_sched.apply_result({bp0->step_id, {{"B", 4, {10}, false}}});
    for (std::size_t pos = 4; pos < 7; ++pos) {
        const auto bd = tight_sched.step();
        CHECK(bd && bd->items[0] == (ScheduledItem{"B", pos, pos + 1, true}));
        tight_sched.apply_result({bd->step_id, {{"B", pos + 1, {static_cast<TokenId>(11 + pos - 4)}, false}}});
    }
    CHECK(tight_kv.capacities()[0].free == 0);
    // [7, 8) 本步仍在页 1 内，池已满（无法预备页 2），但本步仍必须正常放行并经 EOS 收尾释放。
    const auto bd4 = tight_sched.step();
    CHECK(bd4 && bd4->items[0] == (ScheduledItem{"B", 7, 8, true}));
    tight_sched.apply_result({bd4->step_id, {{"B", 8, {99}, false}}});
    CHECK(!tight_sched.step().has_value());
    CHECK(tight_kv.find_request("B") == nullptr && tight_kv.capacities(/*include_reclaimable=*/true)[0].free == 2);
}

}  // namespace

int main() {
    chunked_prefill_publish_and_handoff_lifecycle();
    dynamic_chunking_fills_uncached_token_budget();
    prefill_full_prefix_hit_keeps_last_token_for_sampling();
    pipelined_decode_overlap_and_eos_draining();
    mid_flight_cancellation_waits_for_drain_before_releasing_kv();
    oom_stops_batching_in_fcfs_order();
    partial_confirmation_drains_resumes_and_failure_cleans_up();
    hybrid_role_prefill_first_transitions_to_decode_and_batches();
    waiting_delayed_admission_and_hybrid_full_pool_runs_decode();
    mtp_decode_bounded_overlap_swa_lookahead_and_kda_checkpoint();
    decode_page_watermark_skip_and_proactive_lookahead_prealloc();
    return 0;
}
