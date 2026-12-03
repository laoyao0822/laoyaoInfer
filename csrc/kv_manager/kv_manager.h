#pragma once

#include "kv_manager/kv_allocator/kv_allocator.h"
#include "kv_manager/pending_kv.h"
#include "kv_manager/prefix_manager/prefix_manager.h"
#include "kv_manager/types/kv_exchange.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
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

    // 建立实例的前缀布局，按 pool_sizes 的顺序初始化物理池。
    KVManager(std::size_t page_size, std::string_view cache_namespace, std::vector<CacheGroup> groups,
              EvictionPolicyFactory policy_factory = make_lru_eviction_policy,
              std::span<const std::size_t> pool_sizes = {});
    // 控制线程读取容量快照，数组下标即 PoolId。
    [[nodiscard]] std::vector<PoolCapacity> capacities() const { return allocator_.capacities(); }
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

    const BlockHashChain empty_chain_;
    KVAllocator allocator_;
    PrefixManager prefixes_;
    std::unordered_map<std::string, RequestKV> requests_;
    std::shared_ptr<PendingKV::Producers> producers_ = std::make_shared<PendingKV::Producers>();
    std::uint64_t next_production_id_ = 1;
};

}  // namespace laoyao::infer
