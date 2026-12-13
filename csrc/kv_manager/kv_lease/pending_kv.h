#pragma once

#include "kv_manager/kv_lease/page_rollback.h"
#include "kv_manager/kv_lease/prefix_pin.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace laoyao::infer {

// 一次申请的分段租约。Scheduler 在控制线程持有和归还，已登记的任务持有到收尾。
class PendingKV {
public:
    PendingKV() = default;
    PendingKV(const PendingKV&) = delete;
    PendingKV& operator=(const PendingKV&) = delete;
    // 原生产租约的最后一份引用归还时，撤销尚未交回的生产登记。
    ~PendingKV();

    enum class State { Pending, Ready, Failed };

    struct Target {
        std::size_t group_id;
        std::size_t end;
        std::span<const std::size_t> after{};  // 本次申请中用作输入的前置目标下标。
        // true = 发布进 PrefixManager（全局去重）；false = 请求独占槽（如 P->D 未满尾页 / KDA 活槽，不入全局索引）。
        bool publish = true;
    };

    struct Segment {
        PrefixKey key;
        std::size_t end;
        std::uint64_t production_id;  // 已在索引中的资源为 0，在途生产按次编号。
        State state = State::Pending;
        PrefixPin pin;  // Ready 且已入全局索引时保护这一个槽位。
        // Ready 但全局索引已被其他存储池域占用时，持有本域自产的独占资源并在析构时通过 rollback 归还。
        std::optional<PrefixResource> owned_resource{};
        std::weak_ptr<detail::PageRollbackBridge> rollback{};
        std::vector<PoolId> pools{};          // 本段生产目标物理页所在池集合（用于多池域并发去重过滤）。
        std::vector<PoolId> allowed_pools{};  // 本段生产方允许接受的物理池集合（空表示不限）。
        std::vector<std::shared_ptr<const Segment>> inputs;  // 生产期间持有前置段，收尾时归还。
        std::optional<BlockHash> parent{};  // 前一逻辑页的哈希，首页为空。
        std::vector<std::weak_ptr<Segment>> dependents;  // 依赖本段的在途下游段，失败时级联关闭。

        ~Segment();
        // 所有前置段都已发布时，这段计算具备所需的 KV 输入。
        bool inputs_ready() const;
        // Ready 时返回可安装进 RequestKV 的资源（优先全局索引 pin，否则返回本域独占资源）。
        [[nodiscard]] const PrefixResource* ready_resource() const noexcept {
            if (pin.size() > 0) return &pin[0];
            return owned_resource ? &*owned_resource : nullptr;
        }
    };

    // 与申请时的目标顺序一致，同一段的所有使用者都能看到它的完成状态。
    const Segment& operator[](std::size_t i) const { return *parts_[i].segment; }
    // 返回此次申请覆盖的目标数。
    std::size_t size() const { return parts_.size(); }
    // 只有首次登记该段的租约可以交回它的生产结果。
    bool produces(std::size_t i) const { return parts_[i].produces; }
    // 是否在结算时发布进 PrefixManager（false 表示安装到请求独占槽）。
    bool publishes(std::size_t i) const { return parts_[i].publish; }
    // 当申请开启 allocate_targets 且 produces(i) == true 时，返回由本租约 RAII 托管的目标物理页。
    std::span<const PhysicalPage> dst_pages(std::size_t i) const { return parts_[i].allocated_pages; }

private:
    friend class KVManager;
    struct Part {
        std::shared_ptr<Segment> segment;
        bool produces = false;
        bool publish = true;
        std::vector<PhysicalPage> allocated_pages{};
    };
    struct Producers {
        // 同一 PrefixKey 可存在多个不同物理池域的在途生产者，匹配时按 allowed_pools 过滤。
        std::map<PrefixKey, std::vector<std::shared_ptr<Segment>>> by_key;
        mutable std::mutex mutex;
        // 非阻塞检查当前是否存在在途生产，锁忙时近似返回 false。
        bool has_pending() const;
        // 非阻塞检查指定槽位是否在生产中，锁忙时近似返回 false。
        bool contains(const PrefixKey& key) const;
    };
    // 交付就绪 pin / 本域独占资源，或结束失败的生产，同时归还输入和生产登记。
    static void finish(Segment& segment, Producers* producers, PrefixPin pin = {},
                       std::optional<PrefixResource> owned_resource = std::nullopt,
                       std::weak_ptr<detail::PageRollbackBridge> rollback = {});

    std::string request_id_;
    std::weak_ptr<Producers> producers_;  // 租约可比实例活得更久。
    std::weak_ptr<detail::PageRollbackBridge> rollback_;
    std::shared_ptr<const PrefixPin> prefix_;  // 在途任务持有租约期间，匹配到的输入仍可读。
    std::vector<Part> parts_;
};

}  // namespace laoyao::infer
