#include "../scheduler/check.h"
#include "kv_manager/kv_allocator/kv_allocator.h"

#include <cstddef>
#include <span>
#include <stdexcept>

using namespace laoyao::infer;

namespace {

// 两笔预留共享页池和状态池，部分领用后撤销，只退回本笔的剩余额度。
void reservations_across_pools() {
    const std::size_t sizes[]{4, 2};
    const std::size_t first_need[]{3, 1};
    const std::size_t too_many_states[]{1, 2};
    const std::size_t second_need[]{1, 1};
    KVAllocator allocator(sizes);
    const auto first = allocator.try_reserve(first_need).value();
    CHECK(!allocator.try_reserve(too_many_states));
    const auto second = allocator.try_reserve(second_need).value();
    auto pools = allocator.capacities();
    CHECK(pools.size() == 2);
    CHECK(pools[0].total == 4 && pools[0].free == 4 && pools[0].reserved == 4);
    CHECK(pools[1].total == 2 && pools[1].free == 2 && pools[1].reserved == 2);

    try {
        (void)allocator.acquire(0, second, 2);
        CHECK(false);
    } catch (const std::invalid_argument&) {}
    const auto pages = allocator.acquire(0, first, 2);
    CHECK(pages.size() == 2 && pages[0] != pages[1]);
    CHECK(allocator.capacity(0).free == 2 && allocator.capacity(0).reserved == 2);
    allocator.cancel(first);
    pools = allocator.capacities();
    CHECK(pools[0].free == 2 && pools[0].reserved == 1);
    CHECK(pools[1].free == 2 && pools[1].reserved == 1);

    const auto page = allocator.acquire(0, second, 1);
    const auto state = allocator.acquire(1, second, 1);
    CHECK(allocator.capacity(0).reserved == 0 && allocator.capacity(1).reserved == 0);
    allocator.release(0, pages);
    allocator.release(0, page);
    CHECK(allocator.capacity(0).free == 4 && allocator.capacity(1).free == 1);
    allocator.release(1, state);
    pools = allocator.capacities();
    CHECK(pools[0].free == 4 && pools[1].free == 2);
}

// 请求归还两页后，传输仍持有的那一页要等传输完成才能再次分配。
void shared_page_outlives_request() {
    const std::size_t both[]{2};
    const std::size_t one[]{1};
    KVAllocator allocator(both);
    const auto pages = allocator.acquire(0, allocator.try_reserve(both).value(), 2);
    const auto transfer_page = std::span(pages).last(1);
    allocator.acquire(0, transfer_page);
    allocator.release(0, pages);
    CHECK(allocator.capacity(0).free == 1 && !allocator.try_reserve(both));

    const auto next = allocator.acquire(0, allocator.try_reserve(one).value(), 1);
    CHECK(next.front() == pages.front());
    allocator.release(0, transfer_page);
    const auto last = allocator.acquire(0, allocator.try_reserve(one).value(), 1);
    CHECK(last.front() == transfer_page.front());
    allocator.release(0, next);
    allocator.release(0, last);
    CHECK(allocator.capacity(0).free == 2);
}

}  // namespace

int main() {
    reservations_across_pools();
    shared_page_outlives_request();
}
