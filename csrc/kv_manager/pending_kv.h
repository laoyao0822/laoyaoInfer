#pragma once

#include "kv_manager/prefix_pin.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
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
    };

    struct Segment {
        PrefixKey key;
        std::size_t end;
        std::uint64_t production_id;  // 已在索引中的资源为 0，在途生产按次编号。
        State state = State::Pending;
        PrefixPin pin;  // Ready 时保护这一个槽位。
        std::vector<std::shared_ptr<const Segment>> inputs;  // 生产期间持有前置段，收尾时归还。
        std::optional<BlockHash> parent{};  // 前一逻辑页的哈希，首页为空。

        // 所有前置段都已发布时，这段计算具备所需的 KV 输入。
        bool inputs_ready() const;
    };

    // 与申请时的目标顺序一致，同一段的所有使用者都能看到它的完成状态。
    const Segment& operator[](std::size_t i) const { return *parts_[i].segment; }
    // 返回此次申请覆盖的目标数。
    std::size_t size() const { return parts_.size(); }
    // 只有首次登记该段的租约可以交回它的生产结果。
    bool produces(std::size_t i) const { return parts_[i].produces; }

private:
    friend class KVManager;
    struct Part {
        std::shared_ptr<Segment> segment;
        bool produces;
    };
    struct Producers {
        std::map<PrefixKey, std::shared_ptr<Segment>> by_key;
        mutable std::mutex mutex;
        std::uint64_t revision = 0;  // 登记或移除生产者时递增，供整批查询核对。
        // 首次读取记录版本。本次忙或版本已变化时返回未持有的锁。
        std::unique_lock<std::mutex> try_read(std::optional<std::uint64_t>& version) const;
        // 检查一项生产及其原始依赖，按生产编号复用本批已经查过的结果。
        std::optional<bool> try_viable(const PrefixKey& key, std::optional<std::uint64_t>& version,
                                       std::unordered_map<std::uint64_t, bool>& known) const;
    };
    // 交付就绪 pin 或结束失败的生产，同时归还输入和生产登记。
    static void finish(Segment& segment, Producers* producers, PrefixPin pin = {});

    std::weak_ptr<Producers> producers_;  // 租约可比实例活得更久。
    std::shared_ptr<const PrefixPin> prefix_;  // 在途任务持有租约期间，匹配到的输入仍可读。
    std::vector<Part> parts_;
};

}  // namespace laoyao::infer
