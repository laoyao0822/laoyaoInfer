#include "../scheduler/check.h"
#include "kv_manager/kv_manager.h"
#include "kv_test_helper.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

using namespace laoyao::infer;

namespace {

constexpr std::array<std::int32_t, 20> tokens{1,  2,  3,  4,  5,  6,  7,  8,  9,  10,
                                              11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
using State = PendingKV::State;
using Target = PendingKV::Target;
using Request = KVManager::Request;
using Completion = KVManager::Completion;

std::vector<PhysicalPage> single_page(PageId page_id) { return {{0, page_id}}; }

// 只申请前缀，和携带待生产目标的请求共用同一个调度入口。
KVManager::Grant match(KVManager& manager, std::string id, std::span<const std::int32_t> input) {
    const std::array requests{Request{std::move(id), input}};
    return manager.exchange(requests).grants.front();
}

// 在纯前缀（无物理池）测试中通过 PendingKV 完成交接预置一个已发布槽位。
bool seed_slot(KVManager& manager, const std::string& id, std::span<const std::int32_t> input, std::size_t group_id,
               std::size_t end, std::vector<PhysicalPage> pages) {
    const std::array targets{Target{group_id, end}};
    const std::array requests{Request{id, input, targets}};
    auto lease = manager.exchange(requests).grants.front().pending;
    if (!lease || !lease->produces(0)) return false;
    const std::array done{Completion{lease, 0, std::move(pages)}};
    return manager.exchange({}, done).accepted.front();
}

// 实例按启动时的池号返回容量，只配置前缀时返回空列表；未知请求和无池分配应报错。
void instance_pool_capacities_and_validation() {
    KVManager manager({.page_size = 4,
                       .cache_namespace = "model",
                       .groups = {CacheGroup::full()},
                       .pool_sizes = {8, 3}});
    const auto pools = manager.capacities();
    CHECK(pools.size() == 2 && pools[0].total == 8 && pools[1].total == 3);
    CHECK(manager.find_request("missing") == nullptr);
    try {
        (void)test::prepare_one(manager, "missing", 4);
        CHECK(false);
    } catch (const std::out_of_range&) {}
    try {
        manager.confirm("missing", std::span(tokens).first(4));
        CHECK(false);
    } catch (const std::out_of_range&) {}

    KVManager prefix_only({.page_size = 4, .cache_namespace = "model", .groups = {CacheGroup::full()}});
    CHECK(prefix_only.capacities().empty());
    (void)match(prefix_only, "q", std::span(tokens).first(4));
    CHECK(test::prepare_one(prefix_only, "q", 0));
    try {
        (void)test::prepare_one(prefix_only, "q", 4);
        CHECK(false);
    } catch (const std::logic_error&) {}

    // 2 组配 3 池时必须显式提供 group_pools，越界池号也应被拒绝。
    try {
        (void)KVManager({.page_size = 4,
                         .cache_namespace = "model",
                         .groups = {CacheGroup::full(), CacheGroup::kda(8)},
                         .pool_sizes = {2, 2, 2}});
        CHECK(false);
    } catch (const std::invalid_argument&) {}
    try {
        (void)KVManager({.page_size = 4,
                         .cache_namespace = "model",
                         .groups = {CacheGroup::full()},
                         .pool_sizes = {8, 3},
                         .group_pools = {{2}}});
        CHECK(false);
    } catch (const std::out_of_range&) {}
}

// 按请求分配（含尾页和 Decode 跨页）、confirm 自动发布、OOM 自动叶到根淘汰与 released 全部归还。
void prepare_confirm_evict_and_release_lifecycle() {
    KVManager manager({.page_size = 4,
                       .cache_namespace = "evict",
                       .groups = {CacheGroup::full()},
                       .pool_sizes = {4}});
    const auto head16 = std::span(tokens).first(16);

    // 请求 A：先 Prefill 到 10（2 整页 + 1 半页尾页），再 Decode 扩展到 16。
    CHECK(match(manager, "A", head16.first(10)).matched_tokens == 0);
    CHECK(test::prepare_one(manager, "A", 10));
    CHECK(manager.capacities()[0].free == 1 && manager.find_request("A")->groups[0].slot_count() == 3);
    // 确认到 10：自动发布前 2 个整页（4、8），半页尾页不发布。
    manager.confirm("A", head16.first(10));
    CHECK(manager.find_request("A")->confirmed_tokens == 10);
    CHECK(manager.search(std::array{Request{"q", head16}})[0].ready_tokens == 8);

    // 确认序列不可回退。
    try {
        manager.confirm("A", head16.first(8));
        CHECK(false);
    } catch (const std::invalid_argument&) {}

    // Decode 在同一尾页推进到 12：0 缺口不新领页；跨页到 14：领第 4 页，池满。
    CHECK(test::prepare_one(manager, "A", 12));
    CHECK(manager.capacities()[0].free == 1);
    CHECK(test::prepare_one(manager, "A", 14));
    CHECK(manager.capacities()[0].free == 0 && manager.find_request("A")->groups[0].slot_count() == 4);
    // 确认到 16：自动发布页 12、16。
    manager.confirm("A", head16);
    CHECK(manager.search(std::array{Request{"q", head16}})[0].ready_tokens == 16);

    // A 还在持有全部 4 页时，新请求 B 无法淘汰（A 仍持请求引用），prepare 失败且不污染 B 账本。
    std::array<std::int32_t, 16> other{};
    for (std::size_t i = 0; i < 16; ++i) other[i] = static_cast<std::int32_t>(100 + i);
    (void)match(manager, "B", other);
    CHECK(!test::prepare_one(manager, "B", 4));
    CHECK(manager.find_request("B")->groups[0].slot_count() == 0);

    // 释放 A 后，4 页仍留在前缀索引中（free = 0，均可淘汰）。
    (void)manager.exchange({}, {}, std::array{std::string{"A"}});
    CHECK(manager.find_request("A") == nullptr && manager.capacities()[0].free == 0);
    CHECK(manager.search(std::array{Request{"q", head16}})[0].ready_tokens == 16);

    // B 申请 2 页（8 token）：自动按叶到根淘汰页 16 和页 12，前 8 个 token 仍可命中。
    CHECK(test::prepare_one(manager, "B", 8));
    CHECK(manager.capacities()[0].free == 0 && manager.find_request("B")->groups[0].slot_count() == 2);
    CHECK(manager.search(std::array{Request{"q", head16}})[0].ready_tokens == 8);

    // C 命中前 8 个 token（共享页 4、8 并各自 pin 保护），此时再扩 B 到 12 必须失败（前 8 被 pin 不可淘汰）。
    auto c_grant = match(manager, "C", head16.first(8));
    CHECK(c_grant.matched_tokens == 8 && manager.find_request("C")->groups[0].slot_count() == 2);
    CHECK(!test::prepare_one(manager, "B", 12));
    CHECK(manager.find_request("B")->groups[0].slot_count() == 2);

    // 释放 B（未发布到索引的 2 页立即回到空闲池），再释放 C，最后新请求可淘汰剩余 2 页拿满 4 页。
    c_grant = {};
    (void)manager.exchange({}, {}, std::array{std::string{"B"}});
    CHECK(manager.capacities()[0].free == 2);
    (void)manager.exchange({}, {}, std::array{std::string{"C"}});
    CHECK(manager.capacities()[0].free == 2);

    (void)match(manager, "D", other);
    CHECK(test::prepare_one(manager, "D", 16));
    CHECK(manager.capacities()[0].free == 0 && manager.search(std::array{Request{"q", head16}})[0].ready_tokens == 0);
    (void)manager.exchange({}, {}, std::array{std::string{"D"}});
    CHECK(manager.capacities()[0].free == 4);
}

// 前缀命中自动入表共享（0 新页分配）、仅补尾页、退出后未发布尾页立即空闲而共享缓存页恢复可淘汰。
void prefix_sharing_and_tail_allocation() {
    KVManager manager({.page_size = 4,
                       .cache_namespace = "share",
                       .groups = {CacheGroup::full()},
                       .pool_sizes = {5}});
    const auto head16 = std::span(tokens).first(16);

    (void)match(manager, "A", head16);
    CHECK(test::prepare_one(manager, "A", 16));
    manager.confirm("A", head16);
    const SlotPages p0(manager.find_request("A")->groups[0].slot(0).begin(),
                       manager.find_request("A")->groups[0].slot(0).end());
    (void)manager.exchange({}, {}, std::array{std::string{"A"}});
    CHECK(manager.capacities()[0].free == 1);  // 4 页在索引中，1 页空闲。

    // B 命中前 16 token：直接共享已有 4 页，扩到 16 不耗新页，扩到 18 仅领第 5 页（尾页）。
    CHECK(match(manager, "B", tokens).matched_tokens == 16);
    const auto* req_b = manager.find_request("B");
    CHECK(req_b->confirmed_tokens == 16 && req_b->groups[0].slot_count() == 4);
    CHECK(std::ranges::equal(req_b->groups[0].slot(0), p0));
    CHECK(test::prepare_one(manager, "B", 16) && manager.capacities()[0].free == 1);
    CHECK(test::prepare_one(manager, "B", 18) && manager.capacities()[0].free == 0 && req_b->groups[0].slot_count() == 5);
    // 同一尾页内推进到 20 不再分配。
    CHECK(test::prepare_one(manager, "B", 20) && manager.capacities()[0].free == 0);

    // B 退出：未发布尾页立刻回到 free，前 4 页仍可命中但可被后续请求淘汰。
    (void)manager.exchange({}, {}, std::array{std::string{"B"}});
    CHECK(manager.capacities()[0].free == 1);
    CHECK(manager.search(std::array{Request{"q", head16}})[0].ready_tokens == 16);
}

// Full（双池分片）+ SWA(8) + KDA(8) 混合多池闭环：前缀命中、流水线并发保窗、confirm 释放与精准回池。
void hybrid_full_swa_kda_multi_pool_pipeline() {
    KVManager manager({.page_size = 4,
                       .cache_namespace = "hybrid-closed-loop",
                       .groups = {CacheGroup::full(), CacheGroup::swa(8), CacheGroup::kda(8)},
                       .pool_sizes = {4, 4, 4, 2},
                       .group_pools = {{0, 1}, {2}, {3}}});
    const auto head8 = std::span(tokens).first(8);

    // 1. 种子请求 A：计算 [0, 8)，通过 PendingKV 发布 KDA @8，confirm 自动发布 Full/SWA（不发布 KDA 工作槽）。
    const std::array kda_target{Target{2, 8}};
    auto lease_a = manager.exchange(std::array{Request{"A", head8, kda_target}}).grants.front().pending;
    CHECK(test::prepare_one(manager, "A", 8));
    CHECK(manager.capacities()[0].free == 2 && manager.capacities()[1].free == 2 &&
          manager.capacities()[2].free == 2 && manager.capacities()[3].free == 1);

    // confirm 先于 KDA settle：Full/SWA 自动发布，KDA 工作槽不原地发布，此时前缀尚不可整体恢复。
    manager.confirm("A", head8);
    CHECK(manager.search(std::array{Request{"q", head8}})[0].ready_tokens == 0);
    // 提交 KDA @8 快照（复用 A 算完后不再改写的状态槽），随后退出 A 并归还租约。
    const SlotPages kda_snap(manager.find_request("A")->groups[2].slot(0).begin(),
                             manager.find_request("A")->groups[2].slot(0).end());
    CHECK(manager.exchange({}, std::array{Completion{lease_a, 0, kda_snap}}).accepted.front());
    lease_a.reset();
    (void)manager.exchange({}, {}, std::array{std::string{"A"}});
    // A 退出后：Full 2 页（池 0/1）、SWA 2 页（池 2）、KDA 1 快照（池 3）均在索引中。
    CHECK(manager.capacities()[0].free == 2 && manager.capacities()[1].free == 2 &&
          manager.capacities()[2].free == 2 && manager.capacities()[3].free == 1);

    // 2. 请求 B 命中 [0, 8)：Full/SWA 共享页 0/1，KDA 记录只读 restore_from，尚缺可写工作槽。
    auto b_grant = match(manager, "B", tokens);
    CHECK(b_grant.matched_tokens == 8);
    const auto* req_b = manager.find_request("B");
    CHECK(req_b->confirmed_tokens == 8);
    CHECK(req_b->groups[0].slot_count() == 2 && req_b->groups[1].slot_count() == 2);
    CHECK(req_b->groups[2].slot_count() == 0 && std::ranges::equal(req_b->groups[2].restore_from(), kda_snap));

    // 流水线第 1 步（target = 10）：Full/SWA 各领页 2，KDA 领 1 份可写工作槽（池 3 占满）。
    CHECK(test::prepare_one(manager, "B", 10));
    CHECK(manager.capacities()[0].free == 1 && manager.capacities()[1].free == 1 &&
          manager.capacities()[2].free == 1 && manager.capacities()[3].free == 0);
    CHECK(req_b->groups[2].slot_count() == 1 && !std::ranges::equal(req_b->groups[2].slot(0), kda_snap));

    // 流水线第 2 步（第 1 步尚未确认，target = 13）：Full/SWA 各领页 3（全池占满），KDA 0 缺口；SWA 页 0 与 KDA restore_from 保活。
    CHECK(test::prepare_one(manager, "B", 13));
    CHECK(manager.capacities()[0].free == 0 && manager.capacities()[1].free == 0 &&
          manager.capacities()[2].free == 0 && manager.capacities()[3].free == 0);
    CHECK(req_b->groups[1].slot_base() == 0 && !req_b->groups[2].restore_from().empty());

    // 第 1 步确认到 10：KDA 释放 restore_from（首步已读完），SWA 窗口 [2, 10) 仍保页 0。
    manager.confirm("B", std::span(tokens).first(10));
    CHECK(req_b->groups[2].restore_from().empty() && req_b->groups[1].slot_base() == 0);

    // 确认到 12：Full/SWA 自动发布页 2，SWA 裁剪出窗页 0（页 0 仍在索引中，故池 2 可淘汰）。
    manager.confirm("B", std::span(tokens).first(12));
    CHECK(req_b->groups[1].slot_base() == 1 && req_b->groups[1].slot_count() == 3);

    // B 退出：解除 pin 并归还全部请求侧引用；未发布页 3（池 0/1/2）与 KDA 可写槽（池 3）立即回到 free = 1。
    b_grant = {};
    (void)manager.exchange({}, {}, std::array{std::string{"B"}});
    CHECK(manager.capacities()[0].free == 1 && manager.capacities()[1].free == 1 &&
          manager.capacities()[2].free == 1 && manager.capacities()[3].free == 1);

    // 后续冷启动请求 C 申请 16 token（4 页 Full/SWA、1 槽 KDA）：自动淘汰旧 Full/SWA 缓存，保留未超缺口的 KDA 快照。
    std::array<std::int32_t, 16> fresh{};
    for (std::size_t i = 0; i < 16; ++i) fresh[i] = static_cast<std::int32_t>(200 + i);
    (void)match(manager, "C", fresh);
    CHECK(test::prepare_one(manager, "C", 16));
    (void)manager.exchange({}, {}, std::array{std::string{"C"}});
    const auto mid_caps = manager.capacities();
    CHECK(mid_caps[0].free == 4 && mid_caps[1].free == 4 && mid_caps[2].free == 4 && mid_caps[3].free == 1);

    // 两条并发短请求 D、E 占满池 3 的 2 个 KDA 槽（淘汰残留 KDA 快照）后全部释放，所有池完整恢复。
    std::array<std::int32_t, 4> d_tok{301, 302, 303, 304};
    std::array<std::int32_t, 4> e_tok{401, 402, 403, 404};
    (void)match(manager, "D", d_tok);
    (void)match(manager, "E", e_tok);
    CHECK(test::prepare_one(manager, "D", 4) && test::prepare_one(manager, "E", 4));
    (void)manager.exchange({}, {}, std::array{std::string{"D"}, std::string{"E"}});
    const auto caps = manager.capacities();
    CHECK(caps[0].free == 4 && caps[1].free == 4 && caps[2].free == 4 && caps[3].free == 2);
}

// 多池分片淘汰隔离、不可达预留不白删缓存、以及多组共享同一物理池跨组淘汰。
void multi_pool_sharded_eviction_and_shared_pool() {
    KVManager manager({.page_size = 4,
                       .cache_namespace = "hybrid-pool",
                       .groups = {CacheGroup::full(), CacheGroup::kda(8)},
                       .pool_sizes = {2, 2, 1},
                       .group_pools = {{0, 1}, {2}}});
    const auto head8 = std::span(tokens).first(8);
    const std::array kda_target{Target{1, 8}};
    auto lease = manager.exchange(std::array{Request{"seed", head8, kda_target}}).grants.front().pending;
    CHECK(test::prepare_one(manager, "seed", 8));
    manager.confirm("seed", head8);
    const SlotPages k_pages(manager.find_request("seed")->groups[1].slot(0).begin(),
                            manager.find_request("seed")->groups[1].slot(0).end());
    CHECK(manager.exchange({}, std::array{Completion{lease, 0, k_pages}}).accepted.front());
    (void)manager.exchange({}, {}, std::array{std::string{"seed"}});
    CHECK(manager.capacities()[0].free == 0 && manager.capacities()[1].free == 0 && manager.capacities()[2].free == 0);

    // 池 2 的 KDA 槽仍被 lease->segment.pin 保护，新请求需全池各 1 槽：预留失败且不白删池 0/1 的 Full 缓存。
    std::array<std::int32_t, 8> other{91, 92, 93, 94, 95, 96, 97, 98};
    (void)match(manager, "other", other);
    CHECK(!test::prepare_one(manager, "other", 4));
    CHECK(manager.search(std::array{Request{"q", head8}})[0].ready_tokens == 8);

    // 解除 KDA 的 pin 后，other 自动淘汰 Full 叶页（同步释放池 0/1 各 1 页）和 KDA 快照（池 2），分配成功。
    lease.reset();
    CHECK(test::prepare_one(manager, "other", 4));
    CHECK(manager.capacities()[0].free == 0 && manager.capacities()[1].free == 0 && manager.capacities()[2].free == 0);
    (void)manager.exchange({}, {}, std::array{std::string{"other"}});
    CHECK(manager.capacities()[0].free == 1 && manager.capacities()[1].free == 1 && manager.capacities()[2].free == 1);

    // 多组共享同一个物理池：Full 和 SWA 同在池 0，池 0 满时可跨组回收。
    KVManager shared_pool({.page_size = 4,
                           .cache_namespace = "shared-pool",
                           .groups = {CacheGroup::full(), CacheGroup::swa(4)},
                           .pool_sizes = {2},
                           .group_pools = {{0}, {0}}});
    const auto head4 = std::span(tokens).first(4);
    (void)match(shared_pool, "req", head4);
    CHECK(test::prepare_one(shared_pool, "req", 4));
    shared_pool.confirm("req", head4);
    (void)shared_pool.exchange({}, {}, std::array{std::string{"req"}});
    CHECK(shared_pool.capacities()[0].free == 0);

    (void)match(shared_pool, "next", std::span(other).first(4));
    CHECK(test::prepare_one(shared_pool, "next", 4));
    CHECK(shared_pool.capacities()[0].free == 0);
    (void)shared_pool.exchange({}, {}, std::array{std::string{"next"}});
    CHECK(shared_pool.capacities()[0].free == 2);

    // SWA 活跃请求 confirm 裁剪出窗老页后，老页立即解除 published_pins，即使原请求仍在运行也能被新请求淘汰回收。
    KVManager swa_only({.page_size = 4,
                        .cache_namespace = "swa-live-trim",
                        .groups = {CacheGroup::swa(4)},
                        .pool_sizes = {2}});
    (void)match(swa_only, "live", head8);
    CHECK(test::prepare_one(swa_only, "live", 8));
    swa_only.confirm("live", head8);  // 发布页 0、1，并裁剪出窗页 0（解除页 0 pin 与请求引用）。
    CHECK(swa_only.find_request("live")->groups[0].slot_base() == 1);
    CHECK(swa_only.capacities()[0].free == 0);  // 页 0 在前缀索引中（可淘汰），页 1 仍在 live 窗口内（受 pin 保护）。
    (void)match(swa_only, "newcomer", std::span(other).first(4));
    CHECK(test::prepare_one(swa_only, "newcomer", 4));  // 淘汰出窗页 0 成功分配；但无法再淘汰 live 仍在用的页 1。
    CHECK(!test::prepare_one(swa_only, "newcomer", 8));
    (void)swa_only.exchange({}, {}, std::array{std::string{"live"}, std::string{"newcomer"}});
    CHECK(swa_only.capacities()[0].free == 1);  // newcomer 未发布页立即空闲，live 页 1 留在索引中。
}

// PendingKV 段就绪后，等待方调 prepare() 自动绑入块表，只为额外尾页申请新空间（不重复分配）。
void pending_kv_ready_auto_binds_into_request_kv() {
    KVManager manager({.page_size = 4,
                       .cache_namespace = "pending-bind",
                       .groups = {CacheGroup::full()},
                       .pool_sizes = {4}});
    const auto head12 = std::span(tokens).first(12);
    const std::array targets{Target{0, 4}, Target{0, 8}};
    auto grants = manager.exchange(std::array{Request{"A", head12, targets}, Request{"B", head12, targets}}).grants;
    auto a = grants[0].pending;
    auto b = grants[1].pending;
    CHECK(a->produces(0) && a->produces(1) && !b->produces(0) && !b->produces(1));

    // A 领 2 页并完成生产交接。
    CHECK(test::prepare_one(manager, "A", 8));
    const SlotPages p0(manager.find_request("A")->groups[0].slot(0).begin(),
                       manager.find_request("A")->groups[0].slot(0).end());
    const SlotPages p1(manager.find_request("A")->groups[0].slot(1).begin(),
                       manager.find_request("A")->groups[0].slot(1).end());
    CHECK(manager.exchange({}, std::array{Completion{a, 0, p0}, Completion{a, 1, p1}}).accepted ==
          std::vector<bool>({true, true}));
    CHECK(manager.capacities()[0].free == 2);

    // B 未再次调 exchange，直接 prepare("B", 10)：自动把已 Ready 的页 0/1 绑入 B，仅新领 1 张尾页 2！
    CHECK(test::prepare_one(manager, "B", 10));
    CHECK(manager.capacities()[0].free == 1);
    const auto* req_b = manager.find_request("B");
    CHECK(req_b->groups[0].slot_count() == 3);
    CHECK(std::ranges::equal(req_b->groups[0].slot(0), p0) && std::ranges::equal(req_b->groups[0].slot(1), p1));

    // 确认 B 到 10、释放 A 与 B：未发布尾页 2 立即归还，页 0/1 留在缓存，free = 2。
    a.reset();
    b.reset();
    grants.clear();
    manager.confirm("B", head12.first(10));
    (void)manager.exchange({}, {}, std::array{std::string{"A"}, std::string{"B"}});
    CHECK(manager.capacities()[0].free == 2);
}

// A、B 共用前一页的传输，各自生产分叉页。释放 A 后，传输仍能把结果交给 B。
void shared_transfer_survives_a_fork_and_cancellation() {
    KVManager manager({.page_size = 4, .cache_namespace = "model", .groups = {CacheGroup::full()}});
    const auto head16 = std::span(tokens).first(16);
    std::array<std::int32_t, 16> branch{};
    std::ranges::copy(head16, branch.begin());
    branch[12] = -1;

    CHECK(seed_slot(manager, "seed", head16, 0, 4, single_page(17)));
    const std::vector<PhysicalPage> shared_pages{{2, 7}, {5, 3}};
    CHECK(seed_slot(manager, "seed", head16, 0, 8, shared_pages));

    const std::array<std::size_t, 1> after_transfer{0};
    const std::array targets{Target{0, 12}, Target{0, 16, after_transfer}};
    const std::array requests{Request{"A", head16, targets}, Request{"B", branch, targets}};
    auto grants = manager.exchange(requests).grants;
    auto a = grants[0].pending;
    auto b = grants[1].pending;
    CHECK(grants[0].matched_tokens == 8 && grants[1].matched_tokens == 8);
    CHECK(grants[1].pin->size() == 2 && (*grants[1].pin)[1].pages == shared_pages);
    CHECK(a->produces(0) && a->produces(1) && !b->produces(0) && b->produces(1));
    CHECK((*a)[0].production_id == (*b)[0].production_id && (*a)[1].production_id != (*b)[1].production_id);
    CHECK((*b)[1].inputs.front()->production_id == (*a)[0].production_id);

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
    CHECK(match(manager, "other", head16).matched_tokens == 12);
    CHECK(!manager.exchange({}, transfer).accepted.front());
}

// 已发布的 Full 页可单独读取；上游失败时下游段级联关闭，新请求可立即接管生产。
void hybrid_slots_and_cascade_failure() {
    KVManager manager({.page_size = 4, .cache_namespace = "hybrid", .groups = {CacheGroup::full(), CacheGroup::kda(8)}});
    const auto input = std::span(tokens).first(8);
    CHECK(seed_slot(manager, "A", input, 0, 4, single_page(11)));
    CHECK(seed_slot(manager, "A", input, 0, 8, single_page(12)));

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
    KVManager manager({.page_size = 4,
                       .cache_namespace = "search",
                       .groups = {CacheGroup::full(), CacheGroup::swa(4), CacheGroup::kda(8)}});
    const auto head16 = std::span(tokens).first(16);
    for (std::size_t end : {4, 8, 12, 16}) CHECK(seed_slot(manager, "producer", head16, 0, end, single_page(1)));
    for (std::size_t end : {8, 16}) CHECK(seed_slot(manager, "producer", head16, 1, end, single_page(2)));
    CHECK(seed_slot(manager, "producer", head16, 2, 8, single_page(3)));

    const std::array<std::size_t, 1> first{0}, second{1};
    const std::array targets{Target{1, 4}, Target{1, 12, first}, Target{2, 16, second}};
    const std::array production{Request{"producer", head16, targets}};
    auto lease = manager.exchange(production).grants.front().pending;
    std::array<std::int32_t, 16> fork{};
    std::ranges::copy(head16, fork.begin());
    fork[8] = -1;
    const std::array queries{Request{"new", head16}, Request{"branch", fork}, Request{"short", head16.first(3)}};
    const auto ready = manager.search(queries);
    CHECK(ready.size() == 3 && ready[0].ready_tokens == 8 && ready[0].potential_tokens == -1);
    const auto projected = manager.search(queries, true);
    CHECK(projected.size() == 3 && projected[0].ready_tokens == 8 && projected[0].potential_tokens == 16);
    CHECK(projected[1].ready_tokens == 8 && projected[1].potential_tokens == 8);
    CHECK(projected[2].ready_tokens == 0 && projected[2].potential_tokens == 0);

    // 段 0 失败后整条依赖链级联失败，重做段 0 不会复活原快照；新请求可直接接管快照生产。
    const std::array failed{Completion{lease, 0, {}}};
    CHECK(manager.exchange({}, failed).accepted.front());
    CHECK((*lease)[1].state == State::Failed && (*lease)[2].state == State::Failed);
    const std::array retry{Request{"retry", head16, std::span(targets).first(1)}};
    (void)manager.exchange(retry);
    CHECK(manager.search(queries, true)[0].potential_tokens == 8);
    const std::array snapshot_target{Target{2, 16}};
    const std::array snapshot{Request{"snapshot", head16, snapshot_target}};
    auto replacement = manager.exchange(snapshot).grants.front().pending;
    CHECK(replacement->produces(0));
    const std::array done{Completion{replacement, 0, single_page(5)}};
    CHECK(manager.exchange({}, done).accepted.front());
    const auto published = manager.search(queries, true);
    CHECK(published[0].ready_tokens == 16 && published[0].potential_tokens == 16);
}

// 前缀 pin 在双方都归还后释放；空 targets 不再扣留旧的未提交生产租约；重用请求名按新链匹配。
void release_and_reuse_request_id() {
    KVManager manager({.page_size = 4, .cache_namespace = "model", .groups = {CacheGroup::full()}});
    const auto head16 = std::span(tokens).first(16);
    const auto head4 = head16.first(4);
    CHECK(seed_slot(manager, "A", head4, 0, 4, single_page(17)));
    auto grant = match(manager, "A", head4);
    std::weak_ptr<const PrefixPin> pin = grant.pin;
    grant = {};
    CHECK(!pin.expired());
    auto in_flight = pin.lock();
    const std::array releases{std::string{"A"}};
    (void)manager.exchange({}, {}, releases);
    CHECK((*in_flight)[0].pages == single_page(17));
    in_flight.reset();
    CHECK(pin.expired());

    std::array<std::int32_t, 16> branch{};
    std::ranges::copy(head16, branch.begin());
    branch[0] = -1;
    CHECK(match(manager, "A", branch).matched_tokens == 0);

    const std::array bad_targets{Target{0, 6}};
    const std::array bad{Request{"short", head16, bad_targets}};
    try {
        (void)manager.exchange(bad);
        CHECK(false);
    } catch (const std::invalid_argument&) {}
    CHECK(match(manager, "short", head4).matched_tokens == 4);

    const std::array page{Target{0, 8}};
    const std::array start{Request{"producer", head16, page}};
    auto producer = manager.exchange(start).grants.front().pending;
    const std::array done{Completion{producer, 0, single_page(34)}};
    const std::array shrunk{Request{"producer", head4}};
    try {
        (void)manager.exchange(shrunk, done);
        CHECK(false);
    } catch (const std::invalid_argument&) {}
    CHECK((*producer)[0].state == State::Pending);
    CHECK(manager.exchange({}, done).accepted.front());

    // 上一步未提交的生产租约在下一步传空 targets 时应归还，不能一直占着生产权。
    const std::array tail{Target{0, 12}};
    const std::array queued{Request{"queued", head16, tail}};
    {
        auto abandoned = manager.exchange(queued).grants.front().pending;
        CHECK(abandoned->produces(0));
    }  // Scheduler 放弃提交，只剩管理器侧持有。
    CHECK(match(manager, "queued", head16).pending == nullptr);
    const std::array successor{Request{"successor", head16, tail}};
    auto taken_over = manager.exchange(successor).grants.front().pending;
    CHECK(taken_over->produces(0));
    taken_over.reset();
    const std::array retired{std::string{"successor"}};
    auto replacement = manager.exchange(successor, {}, retired).grants.front().pending;
    CHECK(replacement->produces(0));
}

// 验证纯 PoolId 视角的 prefix_hits_by_pools（含单域多池 Hybrid Full+SWA）与 allowed_pools 隔离，不发生跨池错配。
void prefix_hits_by_pools_and_allowed_pools_isolation() {
    // 域 0 占池 {0 (Full), 1 (SWA)}，域 1 占池 {2 (Full), 3 (SWA)}。
    KVLayout layout{
        .page_size = 4,
        .cache_namespace = "pool-filter",
        .groups = {CacheGroup::full(), CacheGroup::swa(4)},
        .pool_sizes = {8, 8, 8, 8},
        .group_pools = {{0, 2}, {1, 3}},
        .pool_metas = {
            {.tier = PoolTier::DeviceHBM, .domain_id = 0},
            {.tier = PoolTier::DeviceHBM, .domain_id = 0},
            {.tier = PoolTier::DeviceHBM, .domain_id = 1},
            {.tier = PoolTier::DeviceHBM, .domain_id = 1},
        },
    };
    KVManager manager(std::move(layout));
    const auto head8 = std::span(tokens).first(8);
    const std::array<PoolId, 2> pools_d0{0, 1};
    const std::array<PoolId, 2> pools_d1{2, 3};
    const std::array<PoolId, 1> only_p0{0};

    // 请求 A 在池集合 {0, 1} 写满并确认前 8 个 token。
    (void)manager.exchange(std::array{Request{"A", head8, {}, pools_d0}});
    CHECK(test::prepare_one(manager, "A", 8, pools_d0));
    manager.confirm("A", head8);

    // 探测：{0, 1} 完整命中 8 tokens；单池 {0} 缺 SWA 组返回 0；{2, 3} 无命中返回 0。
    const std::array<std::span<const PoolId>, 3> sets{pools_d0, pools_d1, only_p0};
    CHECK(manager.prefix_hits_by_pools(head8, sets) == (std::vector<std::size_t>{8, 0, 0}));

    // 越界 pool_id 直接 fail-fast。
    const std::array<PoolId, 1> bad_pool{9};
    bool threw = false;
    try {
        (void)manager.prefix_hits_by_pools(head8, std::array<std::span<const PoolId>, 1>{bad_pool});
    } catch (const std::out_of_range&) {
        threw = true;
    }
    CHECK(threw);

    // allowed_pools = {0, 1} 精准复用池 {0, 1} 的 8 tokens；allowed_pools = {2, 3} 隔离为 0 并可在 {2, 3} 干净重算。
    const auto g0 = manager.exchange(std::array{Request{"B0", head8, {}, pools_d0}}).grants.front();
    CHECK(g0.matched_tokens == 8);
    const auto* kv0 = manager.find_request("B0");
    CHECK(kv0 && kv0->groups[0].slot(0).front().pool_id == 0 && kv0->groups[1].slot(1).front().pool_id == 1);

    const auto g1 = manager.exchange(std::array{Request{"B1", head8, {}, pools_d1}}).grants.front();
    CHECK(g1.matched_tokens == 0);
    CHECK(test::prepare_one(manager, "B1", 8, pools_d1));
    const auto* kv1 = manager.find_request("B1");
    CHECK(kv1 && kv1->groups[0].slot(0).front().pool_id == 2 && kv1->groups[1].slot(0).front().pool_id == 3);
}

// 验证 LinearState（KDA）Prefill 顺路导出、Decode 双槽 COW 轮转、latest_only/periodic 清理、
// 批量 prepare 必选优先不互抢、满池 best-effort 跳过及可回收余量口径。
void kda_prefill_export_decode_cow_rotation_latest_only_and_full_pool() {
    // 1) Prefill 顺路导出 + 去重 + 取消自动回收 + capacities(include_reclaimable=true)。
    KVManager kv({
        .page_size = 4,
        .cache_namespace = "kda-snap",
        .groups = {CacheGroup::full(), CacheGroup::kda(8, DecodeSnapshotMode::LatestOnly, /*export_align=*/4)},
        .pool_sizes = {16, 4},
        .group_pools = {{0}, {1}},
    });
    const std::vector<std::int32_t> prompt12{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const auto p1 = kv.prepare(std::array{KVManager::StepRequest{"A", 0, 12, prompt12, {}, /*is_prefill=*/true}});
    CHECK(p1.admitted == 1 && p1.matched_tokens[0] == 0);
    const auto* req_a = kv.find_request("A");
    CHECK(req_a != nullptr && req_a->groups[1].slot_count() == 1);
    const auto exp_a = req_a->groups[1].step_export(0, 12);
    CHECK(exp_a.checkpoint_pos == 8 && exp_a.pages.size() == 1);
    CHECK(kv.capacities()[1].free == 2);  // 1 working + 1 snapshot export

    // 确认后快照自动发布且 pins == 0，capacities(true) 应把可回收快照计入可用余量。
    kv.confirm("A", prompt12);
    CHECK(kv.capacities()[1].free == 2);
    CHECK(kv.capacities(true)[1].free == 3);  // 2 free + 1 unpinned KDA snapshot
    CHECK(kv.search(std::array{Request{"q", std::span(prompt12).first(8)}})[0].ready_tokens == 8);

    // 2) 取消未确认的导出请求：导出槽与工作槽全部归还零泄漏。
    const std::vector<std::int32_t> other12{21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32};
    CHECK(kv.prepare(std::array{KVManager::StepRequest{"cancel", 0, 12, other12, {}, true}}).admitted == 1);
    CHECK(kv.capacities()[1].free == 0);
    (void)kv.exchange({}, {}, std::array<std::string, 1>{"cancel"});
    CHECK(kv.capacities()[1].free == 2);

    // 3) Decode 双槽 COW 轮转 + latest_only 仅保留最新 Decode 边界，不误删 Prefill 快照（位置 8）。
    std::vector<std::int32_t> seq = prompt12;
    for (std::size_t pos = 12; pos < 16; ++pos) {
        seq.push_back(static_cast<std::int32_t>(100 + pos));
        CHECK(kv.prepare(std::array{KVManager::StepRequest{"A", pos, pos + 1}}).admitted == 1);
        kv.confirm("A", seq);
    }
    const auto slot_before_rot = kv.find_request("A")->groups[1].slot(0)[0].page_id;
    // 跨边界步 [16, 17)：触发双槽轮转（working 切到 S2，restore_from = S1）。
    seq.push_back(116);
    CHECK(kv.prepare(std::array{KVManager::StepRequest{"A", 16, 17}}).admitted == 1);
    const auto* a_rot = kv.find_request("A");
    CHECK(a_rot->groups[1].slot(0)[0].page_id != slot_before_rot);
    CHECK(!a_rot->groups[1].restore_from().empty() && a_rot->groups[1].restore_from()[0].page_id == slot_before_rot);
    CHECK(a_rot->groups[1].restore_end() == 16);
    kv.confirm("A", seq);
    // 确认 17 后：S1@16 已发布且 restore_from 裁剪归零，S1 转为 pins == 0 可命中可淘汰。
    CHECK(kv.find_request("A")->groups[1].restore_from().empty());
    CHECK(kv.search(std::array{Request{"q16", std::span(seq).first(16)}})[0].ready_tokens == 16);
    CHECK(kv.capacities()[1].free == 1 && kv.capacities(true)[1].free == 3);  // S@8 + S@16 均可回收

    // 继续推进到第二个 Decode 边界 [24, 25)：latest_only 自动摘除旧 Decode 边界 @16，保留 Prefill @8。
    for (std::size_t pos = 17; pos < 24; ++pos) {
        seq.push_back(static_cast<std::int32_t>(100 + pos));
        CHECK(kv.prepare(std::array{KVManager::StepRequest{"A", pos, pos + 1}}).admitted == 1);
        kv.confirm("A", seq);
    }
    seq.push_back(124);
    CHECK(kv.prepare(std::array{KVManager::StepRequest{"A", 24, 25}}).admitted == 1);
    kv.confirm("A", seq);
    CHECK(kv.search(std::array{Request{"q24", std::span(seq).first(24)}})[0].ready_tokens == 24);
    CHECK(kv.search(std::array{Request{"q16", std::span(seq).first(16)}})[0].ready_tokens == 8);  // @16 已清理，@8 完好！
    CHECK(kv.capacities()[1].free == 1 && kv.capacities(true)[1].free == 3);

    // 4) 精确边界终结（is_terminal=true 且无下一步轮转）：直接原地发布工作槽。
    for (std::size_t pos = 25; pos < 32; ++pos) {
        seq.push_back(static_cast<std::int32_t>(100 + pos));
        CHECK(kv.prepare(std::array{KVManager::StepRequest{"A", pos, pos + 1}}).admitted == 1);
        kv.confirm("A", seq, /*is_terminal=*/pos + 1 == 32);
    }
    (void)kv.exchange({}, {}, std::array<std::string, 1>{"A"});
    CHECK(kv.search(std::array{Request{"q32", std::span(seq).first(32)}})[0].ready_tokens == 32);
    CHECK(kv.search(std::array{Request{"q24", std::span(seq).first(24)}})[0].ready_tokens == 8);
    CHECK(kv.capacities()[1].free == 2 && kv.capacities(true)[1].free == 4);

    // 5) 批量 prepare 必选优先不互抢 + 满池 best-effort 跳过不 OOM：
    // KDA 池容量 2：同批 2 条新请求各占 1 个工作槽，必选全部放行；两者的可选快照因余量为 0 静默跳过。
    KVManager tight({
        .page_size = 4,
        .cache_namespace = "kda-tight",
        .groups = {CacheGroup::full(), CacheGroup::kda(8, DecodeSnapshotMode::Periodic, 4)},
        .pool_sizes = {16, 2},
        .group_pools = {{0}, {1}},
    });
    const std::array batch2{
        KVManager::StepRequest{"R1", 0, 8, std::span(prompt12).first(8), {}, true},
        KVManager::StepRequest{"R2", 0, 8, std::span(other12).first(8), {}, true},
    };
    const auto p_tight = tight.prepare(batch2);
    CHECK(p_tight.admitted == 2 && tight.capacities()[1].free == 0);
    CHECK(tight.find_request("R1")->groups[1].step_export(0, 8).checkpoint_pos == 0);
    CHECK(tight.find_request("R2")->groups[1].step_export(0, 8).checkpoint_pos == 0);
    tight.confirm("R1", std::span(prompt12).first(8));
    tight.confirm("R2", std::span(other12).first(8));
    // 满池下 R1 跨边界 Decode [8, 9) 也静默跳过轮转继续原地推进，绝不失败。
    const auto r1_slot = tight.find_request("R1")->groups[1].slot(0)[0].page_id;
    CHECK(tight.prepare(std::array{KVManager::StepRequest{"R1", 8, 9}}).admitted == 1);
    CHECK(tight.find_request("R1")->groups[1].slot(0)[0].page_id == r1_slot);
    CHECK(tight.find_request("R1")->groups[1].restore_from().empty());
}

// 多 DP 域 PendingKV 池隔离与同域去重：
// 1) DP0 已发布前缀到 pool 0 时，DP1（allowed/target={1}）不跨池错绑 pool 0，且 settle 后不丢失自产 pool 1 页；
// 2) 同域并发请求共享同一生产段，跨域并发请求各自独立生产，退出后零泄漏。
void pending_kv_multi_domain_pool_isolation_and_dedup() {
    KVManager kv({
        .page_size = 4,
        .cache_namespace = "dp-pending-iso",
        .groups = {CacheGroup::full()},
        .pool_sizes = {8, 8},
        .group_pools = {{0, 1}},
        .pool_metas = {PoolMeta{.tier = PoolTier::DeviceHBM, .domain_id = 0},
                       PoolMeta{.tier = PoolTier::DeviceHBM, .domain_id = 1}},
    });
    const std::array<PoolId, 1> dp0{0};
    const std::array<PoolId, 1> dp1{1};
    const auto p8 = std::span(tokens).first(8);
    const std::array targets{Target{0, 4}, Target{0, 8}};

    // 1) DP0 先经 PendingKV 发布两页到 pool 0。
    auto g0 = kv.exchange(std::array{Request{.request_id = "dp0-seed",
                                             .token_ids = p8,
                                             .targets = targets,
                                             .allowed_pools = dp0,
                                             .allocate_targets = true,
                                             .target_pools = dp0}})
                  .grants[0];
    CHECK(g0.pending && g0.pending->produces(0) && g0.pending->produces(1));
    CHECK(g0.pending->dst_pages(0)[0].pool_id == 0 && g0.pending->dst_pages(1)[0].pool_id == 0);
    CHECK(kv.exchange({}, std::array{Completion::succeed(g0.pending, 0), Completion::succeed(g0.pending, 1)}).accepted ==
          std::vector<bool>({true, true}));
    g0.pending.reset();
    (void)kv.exchange({}, {}, std::array<std::string, 1>{"dp0-seed"});
    CHECK(kv.capacities()[0].free == 6 && kv.capacities()[1].free == 8);

    // 2) DP1 拉取同前缀，且同域并发第二条请求搭便车：两者均须落入 pool 1，绝不拿到 DP0 的 pool 0！
    auto g1a = kv.exchange(std::array{Request{.request_id = "dp1-a",
                                              .token_ids = p8,
                                              .targets = targets,
                                              .allowed_pools = dp1,
                                              .allocate_targets = true,
                                              .target_pools = dp1}})
                   .grants[0];
    auto g1b = kv.exchange(std::array{Request{.request_id = "dp1-b",
                                              .token_ids = p8,
                                              .targets = targets,
                                              .allowed_pools = dp1,
                                              .allocate_targets = true,
                                              .target_pools = dp1}})
                   .grants[0];
    CHECK(g1a.pending && g1a.pending->produces(0) && g1a.pending->produces(1));
    CHECK(g1a.pending->dst_pages(0)[0].pool_id == 1 && g1a.pending->dst_pages(1)[0].pool_id == 1);
    CHECK(g1b.pending && !g1b.pending->produces(0) && !g1b.pending->produces(1));
    (void)kv.exchange({}, std::array{Completion::succeed(g1a.pending, 0), Completion::succeed(g1a.pending, 1)});
    (void)kv.exchange(std::array{Request{"dp1-a", p8, {}, dp1}, Request{"dp1-b", p8, {}, dp1}});
    g1a.pending.reset();
    g1b.pending.reset();
    for (const char* rid : {"dp1-a", "dp1-b"}) {
        const auto* rkv = kv.find_request(rid);
        CHECK(rkv != nullptr && rkv->confirmed_tokens == 8);
        CHECK(rkv->groups[0].slot(0)[0].pool_id == 1 && rkv->groups[0].slot(1)[0].pool_id == 1);
    }
    (void)kv.exchange({}, {}, std::array<std::string, 2>{"dp1-a", "dp1-b"});
    CHECK(kv.capacities()[0].free == 6 && kv.capacities()[1].free == 8);

    // 3) 全新前缀在 DP0 / DP1 并发在途拉取：互不跨池搭便车，各自落入本域池且无泄漏。
    const std::array<std::int32_t, 8> fresh{91, 92, 93, 94, 95, 96, 97, 98};
    auto c0 = kv.exchange(std::array{Request{.request_id = "c-dp0",
                                             .token_ids = fresh,
                                             .targets = targets,
                                             .allowed_pools = dp0,
                                             .allocate_targets = true,
                                             .target_pools = dp0}})
                  .grants[0];
    auto c1 = kv.exchange(std::array{Request{.request_id = "c-dp1",
                                             .token_ids = fresh,
                                             .targets = targets,
                                             .allowed_pools = dp1,
                                             .allocate_targets = true,
                                             .target_pools = dp1}})
                  .grants[0];
    CHECK(c0.pending->produces(0) && c1.pending->produces(0));
    CHECK(c0.pending->dst_pages(0)[0].pool_id == 0 && c1.pending->dst_pages(0)[0].pool_id == 1);
    (void)kv.exchange({}, std::array{Completion::succeed(c0.pending, 0), Completion::succeed(c0.pending, 1),
                                     Completion::succeed(c1.pending, 0), Completion::succeed(c1.pending, 1)});
    (void)kv.exchange(std::array{Request{"c-dp0", fresh, {}, dp0}, Request{"c-dp1", fresh, {}, dp1}});
    c0.pending.reset();
    c1.pending.reset();
    CHECK(kv.find_request("c-dp0")->groups[0].slot(0)[0].pool_id == 0);
    CHECK(kv.find_request("c-dp1")->groups[0].slot(0)[0].pool_id == 1);
    (void)kv.exchange({}, {}, std::array<std::string, 2>{"c-dp0", "c-dp1"});
    CHECK(kv.capacities()[0].free == 4 && kv.capacities()[1].free == 8);
}

void decode_watermarks_and_request_kv_version_across_groups() {
    // 1) Full + SWA(window=8, extra=3) + MTP KDA(interval=8) 混合组水位与版本号联动验证。
    KVManager kv({
        .page_size = 4,
        .cache_namespace = "decode-watermarks-mtp",
        .groups = {CacheGroup::full(), CacheGroup::swa(8, /*extra_query_tokens=*/3),
                   CacheGroup::kda(8, DecodeSnapshotMode::LatestOnly, 4, /*use_mtp_decode=*/true)},
        .pool_sizes = {16, 16, 8},
        .group_pools = {{0}, {1}, {2}},
    });
    const std::array<std::int32_t, 4> p4{1, 2, 3, 4};
    CHECK(kv.prepare(std::array{
                         KVManager::StepRequest{.request_id = "r1", .begin = 0, .end = 4, .prompt_tokens = p4, .is_prefill = true}})
              .admitted == 1);
    const auto* r1 = kv.find_request("r1");
    CHECK(r1 && r1->version > 0);
    // Full=4, SWA=2*4-3=5, KDA=8-1=7 -> min=4；confirm_at: Full=4, SWA=min(4,12)=4, KDA=8 -> min=4。
    CHECK(r1->decode_prepared_until() == 4 && r1->decode_confirm_at() == 4);

    const auto v_pre_confirm = r1->version;
    kv.confirm("r1", p4);
    CHECK(r1->version > v_pre_confirm && r1->decode_confirm_at() == 8);

    // Decode [4, 8)：Full 补第 1 页(->8)，SWA 补第 2 页(12-3=9)，KDA 挂钩 ckpt@8(->SIZE_MAX)。
    const auto v_before_dec = r1->version;
    CHECK(kv.prepare(std::array{KVManager::StepRequest{.request_id = "r1", .begin = 4, .end = 8, .is_prefill = false}})
              .admitted == 1);
    CHECK(r1->version > v_before_dec);
    CHECK(r1->decode_prepared_until() == 8 && r1->decode_confirm_at() == 8);

    // 页内无变更 prepare 与页内 confirm(6) 不应递增 version。
    const auto v_steady = r1->version;
    CHECK(kv.prepare(std::array{KVManager::StepRequest{.request_id = "r1", .begin = 4, .end = 8, .is_prefill = false}})
              .admitted == 1);
    CHECK(r1->version == v_steady);
    const std::array<std::int32_t, 6> t6{1, 2, 3, 4, 5, 6};
    kv.confirm("r1", t6);
    CHECK(r1->version == v_steady);

    // 确认到 8：发布 Full/SWA 页 1 与 KDA@8，version 自增，confirm_at 推至 12（Full=12, SWA=min(12,12)=12, KDA=16）。
    const std::array<std::int32_t, 8> t8{1, 2, 3, 4, 5, 6, 7, 8};
    kv.confirm("r1", t8);
    CHECK(r1->version > v_steady);
    CHECK(r1->decode_prepared_until() == 8 && r1->decode_confirm_at() == 12);
    (void)kv.exchange({}, {}, std::array<std::string, 1>{"r1"});

    // 2) 非 MTP KDA(interval=8) 双槽 COW 轮转水位：轮转前锁在 8，轮转后 restore_from 驱动 confirm_at=8。
    KVManager kv_cow({
        .page_size = 4,
        .cache_namespace = "decode-watermarks-cow",
        .groups = {CacheGroup::full(), CacheGroup::kda(8, DecodeSnapshotMode::LatestOnly, 4, false)},
        .pool_sizes = {16, 8},
        .group_pools = {{0}, {1}},
    });
    CHECK(kv_cow.prepare(std::array{
                             KVManager::StepRequest{.request_id = "r2", .begin = 0, .end = 4, .prompt_tokens = p4, .is_prefill = true}})
              .admitted == 1);
    kv_cow.confirm("r2", p4);
    CHECK(kv_cow.prepare(std::array{KVManager::StepRequest{.request_id = "r2", .begin = 4, .end = 5, .is_prefill = false}})
              .admitted == 1);
    const auto* r2 = kv_cow.find_request("r2");
    CHECK(r2->decode_prepared_until() == 8 && r2->decode_confirm_at() == 8);
    kv_cow.confirm("r2", t8);
    CHECK(kv_cow.prepare(std::array{KVManager::StepRequest{.request_id = "r2", .begin = 8, .end = 9, .is_prefill = false}})
              .admitted == 1);
    CHECK(!r2->groups[1].restore_from().empty());
    CHECK(r2->decode_prepared_until() == 12 && r2->decode_confirm_at() == 8);
    const std::array<std::int32_t, 9> t9{1, 2, 3, 4, 5, 6, 7, 8, 9};
    kv_cow.confirm("r2", t9);
    CHECK(r2->groups[1].restore_from().empty());
    CHECK(r2->decode_prepared_until() == 12 && r2->decode_confirm_at() == 12);
    (void)kv_cow.exchange({}, {}, std::array<std::string, 1>{"r2"});
}

}  // namespace

// 从 Scheduler 视角验证请求级分配/确认/复用/裁剪/释放闭环，以及批量租约交接与查询。
int main() {
    instance_pool_capacities_and_validation();
    prepare_confirm_evict_and_release_lifecycle();
    prefix_sharing_and_tail_allocation();
    hybrid_full_swa_kda_multi_pool_pipeline();
    multi_pool_sharded_eviction_and_shared_pool();
    pending_kv_ready_auto_binds_into_request_kv();
    shared_transfer_survives_a_fork_and_cancellation();
    hybrid_slots_and_cascade_failure();
    search_ready_and_potential_prefixes();
    release_and_reuse_request_id();
    prefix_hits_by_pools_and_allowed_pools_isolation();
    kda_prefill_export_decode_cow_rotation_latest_only_and_full_pool();
    pending_kv_multi_domain_pool_isolation_and_dedup();
    decode_watermarks_and_request_kv_version_across_groups();
}
