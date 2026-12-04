#pragma once

#include "kv_manager/kv_allocator/kv_allocator.h"
#include "kv_manager/kv_layout.h"
#include "kv_manager/kv_lease/pending_kv.h"
#include "kv_manager/prefix_manager/prefix_manager.h"
#include "kv_manager/request_kv.h"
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
    // 按输入顺序返回近似前缀长度。可由控制线程或外部路由线程并发调用，不阻塞主流程。
    [[nodiscard]] std::vector<kv::SearchResult> search(std::span<const Request> requests,
                                                       bool include_potential = false) const;
    // 先按依赖顺序收回报，再释放退出请求并归还物理页，最后成批匹配前缀入表和登记新增目标。
    [[nodiscard]] BatchResult exchange(std::span<const Request> requests = {},
                                       std::span<const Completion> completions = {},
                                       std::span<const std::string> released = {});
    // 为请求备齐到 target_tokens 所需的全部槽位（含未满尾页）；不足自动淘汰可淘汰前缀，仍不足返回 false 且不改账本。
    [[nodiscard]] bool prepare(const std::string& request_id, std::size_t target_tokens);
    // 确认 GPU 已完成计算到 confirmed_inputs：自动发布新写满整页并裁剪过期槽位，归还不再需要的物理引用。
    void confirm(const std::string& request_id, std::span<const std::int32_t> confirmed_inputs);
    // 只读查看活跃请求的 KV 账本，不存在返回空指针。
    [[nodiscard]] const RequestKV* find_request(const std::string& request_id) const;

private:
    // 在接收任何回报前核对本批输入，包含同一请求的连续追加与释放后重用。
    void validate_requests(std::span<const Request> requests, std::span<const std::string> released) const;
    // 匹配整段前缀并写入请求账本，为显式申请的各槽位分配或复用生产权。
    Grant acquire(const Request& request);
    // 已就绪的槽位取得 pin，其他槽位登记唯一生产者。
    std::shared_ptr<const PendingKV> claim(const Request& request, const RequestKV& local);
    // 只接收原生产租约交回的结果，成功时在一次索引操作中发布并取得 pin。
    bool settle(const Completion& completion);

    bool has_pools() const { return !pool_map_.empty(); }
    bool can_evict_shortfalls(std::span<const std::size_t> counts) const;
    std::size_t evict(PoolId pool, std::size_t target_pages);
    std::optional<ReservationId> try_reserve(std::span<const std::size_t> counts);
    void acquire_physical_pages(std::span<const PhysicalPage> pages);
    void release_physical_pages(std::span<const PhysicalPage> pages);
    void apply_prefix_resource(RequestKV& req, const PrefixResource& resource);
    void sync_pending_ready(RequestKV& req);
    void trim_request(RequestKV& req, std::size_t confirmed_tokens);
    void release_request(const std::string& request_id);

    const BlockHashChain empty_chain_;
    KVAllocator allocator_;
    PrefixManager prefixes_;
    detail::KVPoolMap pool_map_;
    std::unordered_map<std::string, RequestKV> requests_;
    std::shared_ptr<PendingKV::Producers> producers_ = std::make_shared<PendingKV::Producers>();
    std::uint64_t next_production_id_ = 1;
};

}  // namespace laoyao::infer
