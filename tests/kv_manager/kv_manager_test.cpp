#include "../scheduler/check.h"
#include "kv_manager/kv_manager.h"

#include <array>
#include <stdexcept>
#include <utility>

using namespace laoyao::infer;

namespace {

constexpr std::array<std::int32_t, 16> tokens{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
using State = PendingKV::State;
using Target = PendingKV::Target;
using Request = KVManager::Request;
using Completion = KVManager::Completion;

std::vector<PhysicalPage> single_page(PageId page_id) { return {{0, page_id}}; }

PrefixResource slot(std::size_t group_id, std::size_t end, PageId page_id) {
    return {group_id, end, single_page(page_id)};
}

// 只申请前缀，和携带待生产目标的请求共用同一个调度入口。
KVManager::Grant match(KVManager& manager, std::string id, std::span<const std::int32_t> input) {
    const std::array requests{Request{std::move(id), input}};
    return manager.exchange(requests).grants.front();
}

// 实例按启动时的池号返回容量，只配置前缀时返回空列表。
void instance_pool_capacities() {
    const std::size_t sizes[]{8, 3};
    const KVManager manager(4, "model", {CacheGroup::full()}, make_lru_eviction_policy, sizes);
    const auto pools = manager.capacities();
    CHECK(pools.size() == 2 && pools[0].total == 8 && pools[1].total == 3);

    const KVManager prefix_only(4, "model", {CacheGroup::full()});
    CHECK(prefix_only.capacities().empty());
}

// A、B 共用前一页的传输，各自生产分叉页。释放 A 后，传输仍能把结果交给 B。
void shared_transfer_survives_a_fork_and_cancellation() {
    KVManager manager(4, "model", {CacheGroup::full()});
    auto branch = tokens;
    branch[12] = -1;
    CHECK(match(manager, "seed", tokens).matched_tokens == 0);
    CHECK(!manager.publish_ready("seed", tokens, {0, 4, {}}));
    CHECK(manager.publish_ready("seed", tokens, slot(0, 4, 17)));
    const PrefixResource shared{.group_id = 0, .end = 8, .pages = {{2, 7}, {5, 3}}};
    CHECK(manager.publish_ready("seed", tokens, shared));

    const std::array<std::size_t, 1> after_transfer{0};
    const std::array targets{Target{0, 12}, Target{0, 16, after_transfer}};
    const std::array requests{Request{"A", tokens, targets}, Request{"B", branch, targets}};
    auto grants = manager.exchange(requests).grants;
    auto a = grants[0].pending;
    auto b = grants[1].pending;
    CHECK(grants[0].matched_tokens == 8 && grants[1].matched_tokens == 8);
    CHECK(grants[1].pin->size() == 2 && (*grants[1].pin)[1].pages == shared.pages);
    CHECK(a->produces(0) && a->produces(1) && !b->produces(0) && b->produces(1));
    CHECK((*a)[0].production_id == (*b)[0].production_id && (*a)[1].production_id != (*b)[1].production_id);
    CHECK((*b)[1].inputs.front()->production_id == (*a)[0].production_id);
    CHECK(!manager.publish_ready("B", branch, slot(0, 12, 99)));

    std::weak_ptr<const PrefixPin> transfer_input = grants[0].pin;
    grants[0] = {};  // 模拟 A 退出，只把原生产租约留给跨步任务。
    const std::array releases{std::string{"A"}};
    const std::array early{Completion{b, 0, single_page(99)}, Completion{b, 1, single_page(66)}, Completion{a, 1, {}}};
    CHECK(manager.exchange({}, early, releases).accepted == std::vector<bool>({false, false, true}));
    CHECK((*a)[1].state == State::Failed && (*b)[1].state == State::Pending);
    (void)manager.exchange();
    CHECK(!transfer_input.expired() && (*b)[0].state == State::Pending);

    const std::array readers{Request{"C", branch}};
    const std::vector<PhysicalPage> transferred_pages{{1, 55}, {3, 55}};
    const std::array transfer{Completion{a, 0, transferred_pages}};
    auto arrived = manager.exchange(readers, transfer);
    CHECK(arrived.accepted.front() && arrived.grants.front().matched_tokens == 12);
    CHECK((*b)[0].pin[0].pages == transferred_pages && (*b)[1].inputs.front()->state == State::Ready);
    const std::array computed{Completion{b, 1, single_page(66)}};
    CHECK(manager.exchange(readers, computed).grants.front().matched_tokens == 16);
    CHECK(match(manager, "other", tokens).matched_tokens == 12);
    CHECK(!manager.exchange({}, transfer).accepted.front());
}

// 已发布的 Full 页可单独读取；上游失败时下游段级联关闭，新请求可立即接管生产。
void hybrid_slots_and_cascade_failure() {
    KVManager manager(4, "hybrid", {CacheGroup::full(), CacheGroup::kda(8)});
    const auto input = std::span(tokens).first(8);
    CHECK(match(manager, "A", input).matched_tokens == 0);
    CHECK(!manager.publish_ready("A", input.first(4), slot(0, 8, 12)));
    CHECK(manager.publish_ready("A", input, slot(0, 4, 11)));
    CHECK(manager.publish_ready("A", input, slot(0, 8, 12)));
    const std::array<std::size_t, 1> after_snapshot{1};
    const std::array targets{Target{0, 8}, Target{1, 8}, Target{0, 12, after_snapshot}};
    const auto extended = std::span(tokens).first(12);
    const std::array requests{Request{"A", extended, targets}, Request{"B", extended, targets}};
    auto grants = manager.exchange(requests).grants;
    auto a = grants[0].pending;
    auto b = grants[1].pending;
    CHECK(grants[1].matched_tokens == 0);
    CHECK(!a->produces(0) && (*a)[0].state == State::Ready && (*a)[0].pin[0].pages == single_page(12));
    CHECK(a->produces(1) && !b->produces(1));

    // 段 1 失败后，依赖它的段 2 立即级联失败并释放登记，旧回包均被拒绝。
    const std::array stop{Completion{a, 1, {}}};
    CHECK(manager.exchange({}, stop).accepted.front());
    CHECK((*b)[1].state == State::Failed && (*b)[2].state == State::Failed);
    const std::array stale_downstream{Completion{a, 2, single_page(99)}, Completion{a, 2, {}}};
    CHECK(manager.exchange({}, stale_downstream).accepted == std::vector<bool>({false, false}));

    // 无需手工清理旧下游，新申请可直接接管段 1 和段 2 的生产权。
    auto next = manager.exchange(requests).grants[0].pending;
    CHECK(next->produces(1) && next->produces(2));
    CHECK((*next)[1].production_id != (*a)[1].production_id && (*next)[2].production_id != (*a)[2].production_id);
    const std::array receipts{Completion{a, 1, single_page(90)}, Completion{next, 1, single_page(21)}};
    const std::array readers{Request{"C", input}};
    auto batch = manager.exchange(readers, receipts);
    CHECK(batch.accepted == std::vector<bool>({false, true}));
    CHECK(batch.grants.front().matched_tokens == 8 && batch.grants.front().pin->size() == 3);
}

// 同一批查询分别看到已发布的前缀，以及把仍可完成的生产算进去后的前缀。
void search_ready_and_potential_prefixes() {
    KVManager manager(4, "search", {CacheGroup::full(), CacheGroup::swa(4), CacheGroup::kda(8)});
    (void)match(manager, "producer", tokens);
    for (std::size_t end : {4, 8, 12, 16}) CHECK(manager.publish_ready("producer", tokens, slot(0, end, 1)));
    for (std::size_t end : {8, 16}) CHECK(manager.publish_ready("producer", tokens, slot(1, end, 2)));
    CHECK(manager.publish_ready("producer", tokens, slot(2, 8, 3)));

    const std::array<std::size_t, 1> first{0}, second{1};
    const std::array targets{Target{1, 4}, Target{1, 12, first}, Target{2, 16, second}};
    const std::array production{Request{"producer", tokens, targets}};
    auto lease = manager.exchange(production).grants.front().pending;
    auto fork = tokens;
    fork[8] = -1;
    const std::array queries{Request{"new", tokens}, Request{"branch", fork}, Request{"short", std::span(tokens).first(3)}};
    const auto ready = manager.search(queries).value();
    CHECK(ready.size() == 3 && ready[0].ready_tokens == 8 && ready[0].potential_tokens == -1);
    const auto projected = manager.search(queries, true).value();
    CHECK(projected.size() == 3 && projected[0].ready_tokens == 8 && projected[0].potential_tokens == 16);
    CHECK(projected[1].ready_tokens == 8 && projected[1].potential_tokens == 8);
    CHECK(projected[2].ready_tokens == 0 && projected[2].potential_tokens == 0);

    // 段 0 失败后整条依赖链级联失败，重做段 0 不会复活原快照；新请求可直接接管快照生产。
    const std::array failed{Completion{lease, 0, {}}};
    CHECK(manager.exchange({}, failed).accepted.front());
    CHECK((*lease)[1].state == State::Failed && (*lease)[2].state == State::Failed);
    const std::array retry{Request{"retry", tokens, std::span(targets).first(1)}};
    (void)manager.exchange(retry);
    CHECK(manager.search(queries, true).value()[0].potential_tokens == 8);
    const std::array snapshot_target{Target{2, 16}};
    const std::array snapshot{Request{"snapshot", tokens, snapshot_target}};
    auto replacement = manager.exchange(snapshot).grants.front().pending;
    CHECK(replacement->produces(0));
    const std::array done{Completion{replacement, 0, single_page(5)}};
    CHECK(manager.exchange({}, done).accepted.front());
    const auto published = manager.search(queries, true).value();
    CHECK(published[0].ready_tokens == 16 && published[0].potential_tokens == 16);
}

// 前缀 pin 在双方都归还后释放；空 targets 不再扣留旧的未提交生产租约；重用请求名按新链匹配。
void release_and_reuse_request_id() {
    KVManager manager(4, "model", {CacheGroup::full()});
    const auto head = std::span(tokens).first(4);
    CHECK(match(manager, "A", head).matched_tokens == 0);
    CHECK(manager.publish_ready("A", head, slot(0, 4, 17)));
    auto grant = match(manager, "A", head);
    std::weak_ptr<const PrefixPin> pin = grant.pin;
    grant = {};
    CHECK(!pin.expired());
    auto in_flight = pin.lock();
    const std::array releases{std::string{"A"}};
    (void)manager.exchange({}, {}, releases);
    CHECK((*in_flight)[0].pages == single_page(17));
    in_flight.reset();
    CHECK(pin.expired());
    auto branch = tokens;
    branch[0] = -1;
    CHECK(match(manager, "A", branch).matched_tokens == 0);
    CHECK(!manager.publish_ready("A", tokens, slot(0, 8, 88)));

    const std::array bad_targets{Target{0, 6}};
    const std::array bad{Request{"short", tokens, bad_targets}};
    try {
        (void)manager.exchange(bad);
        CHECK(false);
    } catch (const std::invalid_argument&) {}
    CHECK(match(manager, "short", head).matched_tokens == 4);

    const std::array page{Target{0, 8}};
    const std::array start{Request{"producer", tokens, page}};
    auto producer = manager.exchange(start).grants.front().pending;
    const std::array done{Completion{producer, 0, single_page(34)}};
    const std::array shrunk{Request{"producer", head}};
    try {
        (void)manager.exchange(shrunk, done);
        CHECK(false);
    } catch (const std::invalid_argument&) {}
    CHECK((*producer)[0].state == State::Pending);
    CHECK(manager.exchange({}, done).accepted.front());

    // 上一步未提交的生产租约在下一步传空 targets 时应归还，不能一直占着生产权。
    const std::array tail{Target{0, 12}};
    const std::array queued{Request{"queued", tokens, tail}};
    {
        auto abandoned = manager.exchange(queued).grants.front().pending;
        CHECK(abandoned->produces(0));
    }  // Scheduler 放弃提交，只剩管理器侧持有。
    CHECK(match(manager, "queued", tokens).pending == nullptr);
    const std::array successor{Request{"successor", tokens, tail}};
    auto taken_over = manager.exchange(successor).grants.front().pending;
    CHECK(taken_over->produces(0));
    taken_over.reset();
    const std::array retired{std::string{"successor"}};
    auto replacement = manager.exchange(successor, {}, retired).grants.front().pending;
    CHECK(replacement->produces(0));
}

}  // namespace

// 从 Scheduler 视角验证容量查询、批量申请、按段发布和租约归还。
int main() {
    instance_pool_capacities();
    shared_transfer_survives_a_fork_and_cancellation();
    hybrid_slots_and_cascade_failure();
    search_ready_and_potential_prefixes();
    release_and_reuse_request_id();
}
