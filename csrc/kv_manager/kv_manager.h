#pragma once

#include "kv_manager/kv_allocator/kv_allocator.h"
#include "kv_manager/kv_layout.h"
#include "kv_manager/pending_kv.h"
#include "kv_manager/prefix_manager/prefix_manager.h"
#include "kv_manager/types/kv_exchange.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace laoyao::infer {

// 每个实例的控制线程在调度边界交接租约。前缀索引和在途生产共用 PrefixKey。
class KVManager {
public:
    using Request = kv::Request;
    using Grant = kv::Grant;
    using Completion = kv::Completion;
    using BatchResult = kv::BatchResult;

    // 按实例 KV 布局初始化前缀索引、物理显存池及组-池映射。
    explicit KVManager(KVLayout layout);
    // 控制线程读取容量快照，数组下标即 PoolId。
    [[nodiscard]] std::vector<PoolCapacity> capacities() const { return allocator_.capacities(); }
    // 跨池原子预留。某池余量不足时调用 evict() 回收关联缓存并归还物理引用，再重试预留。
    [[nodiscard]] std::optional<ReservationId> try_reserve(std::span<const std::size_t> counts);
    // 为指定物理池淘汰关联缓存组并归还索引物理引用，返回实际新腾出的空闲页数。
    [[nodiscard]] std::size_t evict(PoolId pool, std::size_t target_pages);
    // 撤销这笔预留尚未领取的部分。
    void cancel_reservation(ReservationId reservation) { allocator_.cancel(reservation); }
    // 在指定池分次领用预留，每个返回的页号自带 1 份引用。
    [[nodiscard]] std::vector<PageId> acquire_pages(PoolId pool, ReservationId reservation, std::size_t count) {
        return allocator_.acquire(pool, reservation, count);
    }
    // 为已持有的物理页增加 1 份引用，供共享读方或在途任务独立持有。
    void acquire_pages(PoolId pool, std::span<const PageId> pages) { allocator_.acquire(pool, pages); }
    // 归还物理页的 1 份引用，引用归零时回到空闲池。
    void release_pages(PoolId pool, std::span<const PageId> pages) { allocator_.release(pool, pages); }
    // 按输入顺序返回近似前缀长度。可由控制线程或外部路由线程并发调用，不阻塞主流程。
    [[nodiscard]] std::vector<kv::SearchResult> search(std::span<const Request> requests,
                                                       bool include_potential = false) const;
    // 先按依赖顺序收回报，再归还请求引用，最后成批匹配和登记新增目标。
    [[nodiscard]] BatchResult exchange(std::span<const Request> requests = {},
                                       std::span<const Completion> completions = {},
                                       std::span<const std::string> released = {});
    // 直接发布实际输入已确认的本地资源。有在途生产的槽位由对应租约交接。
    [[nodiscard]] bool publish_ready(const std::string& request_id, std::span<const std::int32_t> confirmed_inputs,
                                     PrefixResource resource);

private:
    struct RequestKV {
        BlockHashChain chain;
        Grant grant{};
    };

    // 在接收任何回报前核对本批输入，包含同一请求的连续追加与释放后重用。
    void validate_requests(std::span<const Request> requests, std::span<const std::string> released) const;
    // 匹配整段前缀，并为显式申请的各槽位分配或复用生产权。
    Grant acquire(const Request& request);
    // 已就绪的槽位取得 pin，其他槽位登记唯一生产者。
    std::shared_ptr<const PendingKV> claim(const Request& request, const RequestKV& local);
    // 只接收原生产租约交回的结果，成功时在一次索引操作中发布并取得 pin。
    bool settle(const Completion& completion);

    bool has_pools() const { return !pool_map_.empty(); }
    bool can_evict_shortfalls(std::span<const std::size_t> counts) const;
    void acquire_index_pages(std::span<const PhysicalPage> pages);
    void release_index_pages(std::span<const PhysicalPage> pages);

    const BlockHashChain empty_chain_;
    KVAllocator allocator_;
    PrefixManager prefixes_;
    detail::KVPoolMap pool_map_;
    std::unordered_map<std::string, RequestKV> requests_;
    std::shared_ptr<PendingKV::Producers> producers_ = std::make_shared<PendingKV::Producers>();
    std::uint64_t next_production_id_ = 1;
};

}  // namespace laoyao::infer
