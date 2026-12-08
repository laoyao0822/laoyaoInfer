#pragma once

#include "kv_manager/kv_allocator/kv_allocator.h"
#include "kv_manager/kv_layout.h"
#include "kv_manager/kv_lease/pending_kv.h"
#include "kv_manager/prefix_manager/prefix_manager.h"
#include "kv_manager/request_kv.h"
#include "kv_manager/types/kv_exchange.h"
#include "monitor/observer/kv_observer.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace laoyao::infer {

// 每个共享域实例的控制线程独占一份，统一管辖多级多域物理池、PrefixManager、KVAllocator 与 PendingKV 租约。
class KVManager {
public:
    using Request = kv::Request;
    using Grant = kv::Grant;
    using Completion = kv::Completion;
    using MigrationCompletion = kv::MigrationCompletion;
    using BatchResult = kv::BatchResult;

    // 按实例 KV 布局初始化前缀索引、多级物理池及组-池映射；observer 留空时零监控开销。
    explicit KVManager(KVLayout layout, KVObserver* observer = nullptr);
    [[nodiscard]] std::size_t page_size() const { return empty_chain_.page_size(); }
    // 控制线程读取容量快照，数组下标即 PoolId。
    [[nodiscard]] std::vector<PoolCapacity> capacities() const { return allocator_.capacities(); }
    // 读取各物理池静态元信息（PoolTier、所属域、配对降级池与 TP 共享标记）。
    [[nodiscard]] std::span<const PoolMeta> pool_metas() const { return allocator_.metas(); }
    [[nodiscard]] PoolTier pool_tier(PoolId pool) const { return allocator_.tier(pool); }
    // 按输入顺序返回近似前缀长度。可由控制线程或外部路由线程并发调用，不阻塞主流程。
    [[nodiscard]] std::vector<kv::SearchResult> search(std::span<const Request> requests,
                                                       bool include_potential = false) const;
    // 单次哈希计算与单次短锁，按候选存储池集合（纯 PoolId 视角）返回各自已发布且可恢复的连续前缀 token 数（不加 pin、不刷 LRU）。
    [[nodiscard]] std::vector<std::size_t> prefix_hits_by_pools(
        std::span<const std::int32_t> token_ids, std::span<const std::span<const PoolId>> pool_sets) const;
    // 按序结算 PendingKV 与 MigrationLease 回报、释放退出请求、成批匹配前缀入表，并按需执行水位 Drop 与颁发新迁址租约。
    [[nodiscard]] BatchResult exchange(std::span<const Request> requests = {},
                                       std::span<const Completion> completions = {},
                                       std::span<const std::string> released = {},
                                       std::span<const MigrationCompletion> migrations = {},
                                       bool plan_watermark = false);
    // 为请求备齐到 target_tokens 所需的全部槽位（含未满尾页）；
    // 若请求账本含 L2 HostDRAM 命中页，将其与新增缺口合并原子预留 HBM、原地替换为 HBM 页并向 promotions 追加 Promote 租约；
    // target_pools 显式指定本步写入的目标存储池，留空时默认仅使用各组的 DeviceHBM 池（不误领共享 DRAM）。
    [[nodiscard]] bool prepare(const std::string& request_id, std::size_t target_tokens,
                               std::span<const PoolId> target_pools = {},
                               std::vector<std::shared_ptr<const MigrationLease>>* promotions = nullptr);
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
    // 结算在途本地原地迁址租约：成功时原子 relocate 并归还旧页；中途变热或失败时回滚目标页与源 pin。
    bool settle_migration(const MigrationCompletion& completion);
    // 执行 EvictionPolicy::plan_watermark() 产出的水位决策：先 Drop 腾挪，再为冷 HBM 槽颁发 MigrationLease。
    void apply_watermark(std::vector<std::shared_ptr<const MigrationLease>>& out);

    bool has_pools() const { return !pool_map_.empty(); }
    std::vector<std::vector<PoolId>> resolve_target_pools(std::span<const PoolId> target_pools,
                                                          std::span<const std::size_t> missing) const;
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
    std::uint64_t next_migration_id_ = 1;
    KVObserver* observer_ = nullptr;
    // 置于最后声明以便 ~KVManager() 优先失效弱引用，保证外层 MigrationLease 晚于实例销毁时绝不悬空。
    std::shared_ptr<MigrationLease::RollbackBridge> migration_rollback_;
};

}  // namespace laoyao::infer
