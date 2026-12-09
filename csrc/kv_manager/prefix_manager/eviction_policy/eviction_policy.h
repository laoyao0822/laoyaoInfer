#pragma once

#include "kv_manager/prefix_manager/block_hash.h"
#include "kv_manager/prefix_manager/prefix_resource.h"

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace laoyao::infer {

// 分级水位驱逐配置：使用率超过 high_watermark 触发平滑驱逐，目标降至 low_watermark。
struct WatermarkConfig {
    double hbm_high_watermark = 0.85;
    double hbm_low_watermark = 0.75;
    double dram_high_watermark = 0.90;
    double dram_low_watermark = 0.80;
    std::size_t max_demote_per_step = 32;
    std::size_t max_drop_per_step = 64;

    bool operator==(const WatermarkConfig&) const = default;
};

// 单条水位驱逐决策项：dst_pools 非空表示按池迁移（如 HBM -> 共享 DRAM 降级），为空表示直接 Drop 淘汰。
struct WatermarkVictim {
    BlockHash key;
    std::vector<PoolId> src_pools{};
    std::vector<PoolId> dst_pools{};

    bool operator==(const WatermarkVictim&) const = default;
};

// 单次水位检查产出的本步驱逐计划（先执行 drops 腾挪 DRAM，再执行 demotions）。
struct WatermarkDecision {
    std::vector<WatermarkVictim> demotions{};
    std::vector<WatermarkVictim> drops{};

    [[nodiscard]] bool empty() const { return demotions.empty() && drops.empty(); }
};

// 每个缓存组持有一个独立的淘汰策略实例，由策略内部自行维护按池可淘汰集合与水位驱逐决策。
class EvictionPolicy {
public:
    virtual ~EvictionPolicy() = default;

    // 槽位首次发布进前缀索引时调用，策略可记录其所在 PoolId 等元数据。
    virtual void on_insert(const BlockHash& key, const PrefixResource& resource) = 0;
    // 槽位被命中或访问时调用（如 LRU 刷新时间、LFU 增加频次，FIFO 可留空）。
    virtual void on_access(const BlockHash& key) { (void)key; }
    // 槽位在物理池之间发生迁址（如 HBM <-> DRAM）时调用，同步更新策略的池分桶元数据。
    virtual void on_relocate(const BlockHash& key, const PrefixResource& new_resource) {
        (void)key;
        (void)new_resource;
    }
    // 槽位满足组件的淘汰资格时调用，进入策略内部的可淘汰集合。
    virtual void on_evictable(const BlockHash& key) = 0;
    // 槽位受 pin 或子页保护时调用，移出可淘汰集合但保留策略元数据。
    virtual void on_protected(const BlockHash& key) = 0;
    // 槽位无活跃 pin 时调用（即使仍有缓存子页，仍允许安全 HBM -> DRAM 迁址保留完整前缀链）。
    virtual void on_demotable(const BlockHash& key) { (void)key; }
    // 槽位被 pin 锁住时调用，暂停 HBM -> DRAM 降级资格。
    virtual void on_demote_protected(const BlockHash& key) { (void)key; }
    // 指定键被上层按水位直接删除时调用，清理其在策略中的全部元数据与可淘汰记录。
    virtual void on_erase(const BlockHash& key) { (void)key; }
    // 选出并移除下一个全局淘汰目标，同时清理其元数据；无可淘汰项时返回空。
    [[nodiscard]] virtual std::optional<BlockHash> pop_victim() = 0;
    // 按指定物理池选出并移除下一个淘汰目标；未覆写时退化为全局 pop_victim()。
    [[nodiscard]] virtual std::optional<BlockHash> pop_victim(PoolId pool) {
        (void)pool;
        return pop_victim();
    }
    // 返回当前具备淘汰资格的总槽位数。
    [[nodiscard]] virtual std::size_t evictable_count() const = 0;
    // 返回指定物理池上当前具备淘汰资格的槽位数；未覆写时退化为全局 evictable_count()。
    [[nodiscard]] virtual std::size_t evictable_count(PoolId pool) const {
        (void)pool;
        return evictable_count();
    }
    // 返回指定物理池上当前无活跃 pin（pins == 0，含可级联淘汰父节点）的缓存槽位数。
    [[nodiscard]] virtual std::size_t demotable_count(PoolId pool) const { return evictable_count(pool); }
    // 纯决策接口：根据各物理池当前容量与层级元数据产出本步水位 Demote / Drop 计划，不直接改索引。
    [[nodiscard]] virtual WatermarkDecision plan_watermark(std::span<const PoolCapacity> caps,
                                                           std::span<const PoolMeta> metas) const {
        (void)caps;
        (void)metas;
        return {};
    }
};

using EvictionPolicyFactory = std::function<std::unique_ptr<EvictionPolicy>()>;

// 创建默认的按池感知最近最少使用（LRU）淘汰策略。
[[nodiscard]] std::unique_ptr<EvictionPolicy> make_lru_eviction_policy();

// 创建支持分级高低水位驱逐（HBM -> 共享 DRAM 降级 + DRAM 淘汰）的 LRU 策略。
[[nodiscard]] std::unique_ptr<EvictionPolicy> make_watermark_lru_policy(WatermarkConfig config = {});

}  // namespace laoyao::infer
