#pragma once

#include "kv_manager/kv_allocator/kv_allocator.h"
#include "kv_manager/kv_layout.h"
#include "kv_manager/kv_lease/page_rollback.h"
#include "kv_manager/kv_lease/pending_kv.h"
#include "kv_manager/pool_reserver.h"
#include "kv_manager/prefix_manager/prefix_manager.h"
#include "kv_manager/request_kv.h"
#include "kv_manager/tiered_migrator.h"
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

// 每个共享域实例的控制线程独占一份，对外统一编排请求 KV 账本、前缀复用、多池预留与可选 L1<->L2 本地迁址。
class KVManager {
public:
    using Request = kv::Request;
    using Grant = kv::Grant;
    using Completion = kv::Completion;
    using MigrationCompletion = kv::MigrationCompletion;
    using BatchResult = kv::BatchResult;

    // 按实例 KV 布局初始化前缀索引、多级物理池及内部协作者；observer 留空时零监控开销。
    explicit KVManager(KVLayout layout, KVObserver* observer = nullptr);
    [[nodiscard]] std::size_t page_size() const { return empty_chain_.page_size(); }
    [[nodiscard]] const std::string& cache_namespace() const { return cache_namespace_; }
    [[nodiscard]] std::span<const CacheGroup> groups() const { return prefixes_.groups(); }
    // 计算给定 token 序列的链式逻辑页哈希（纯只读，不修改请求表）。
    [[nodiscard]] std::vector<BlockHash> block_hashes(std::span<const std::int32_t> token_ids) const;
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
    // 启用 L2 且请求账本含 HostDRAM 命中页时，合并升迁与新增缺口一次原子预留 HBM 并向 promotions 追加 Promote 租约；
    // target_pools 显式指定本步写入的目标存储池，留空时默认仅使用各组的 DeviceHBM 池（不误领共享 DRAM）。
    [[nodiscard]] bool prepare(const std::string& request_id, std::size_t target_tokens,
                               std::span<const PoolId> target_pools = {},
                               std::vector<std::shared_ptr<const MigrationLease>>* promotions = nullptr);
    // 确认 GPU 已完成计算到 confirmed_inputs：自动发布新写满整页并裁剪过期槽位，归还不再需要的物理引用。
    void confirm(const std::string& request_id, std::span<const std::int32_t> confirmed_inputs);
    // 只读查看活跃请求的 KV 账本，不存在返回空指针。
    [[nodiscard]] const RequestKV* find_request(const std::string& request_id) const;

private:
    void validate_requests(std::span<const Request> requests, std::span<const std::string> released) const;
    Grant acquire(const Request& request);
    std::shared_ptr<const PendingKV> claim(const Request& request, const RequestKV& local);
    bool settle(const Completion& completion);
    void apply_prefix_resource(RequestKV& req, const PrefixResource& resource);
    void sync_pending_ready(RequestKV& req);
    void trim_request(RequestKV& req, std::size_t confirmed_tokens);
    void release_request(const std::string& request_id);

    std::string cache_namespace_;
    const BlockHashChain empty_chain_;
    KVAllocator allocator_;
    PrefixManager prefixes_;
    detail::KVPoolMap pool_map_;
    PoolReserver reserver_;
    std::unordered_map<std::string, RequestKV> requests_;
    std::shared_ptr<PendingKV::Producers> producers_ = std::make_shared<PendingKV::Producers>();
    std::uint64_t next_production_id_ = 1;
    KVObserver* observer_ = nullptr;
    // 置于最后声明以便 ~KVManager() 优先销毁弱引用桥接，确保外层 PendingKV/MigrationLease 晚于实例销毁时绝不悬空；
    // 未配置 HostDRAM 池时 migrator_ 保持 nullopt，对纯 HBM 实例零开销。
    std::shared_ptr<detail::PageRollbackBridge> page_rollback_;
    std::optional<TieredMigrator> migrator_;
};

}  // namespace laoyao::infer
