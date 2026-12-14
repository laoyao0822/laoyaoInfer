#pragma once

#include "kv_manager/components/full.h"
#include "kv_manager/components/linear_state.h"
#include "kv_manager/components/slot_types.h"
#include "kv_manager/components/swa.h"

#include <cstddef>
#include <span>
#include <variant>

namespace laoyao::infer {

// 单条请求在单个缓存组上的 KV 槽位账本，由对应组件负责前缀绑定、缺口计算、裁剪与回收。
class GroupKV {
public:
    // 登记已就绪的前缀或异步生产资源，返回是否接管及需释放的旧快照。
    [[nodiscard]] PrefixApplyResult apply_prefix(std::size_t end, std::span<const PhysicalPage> pages,
                                                 std::size_t page_size);
    // 统计从 confirmed_tokens 推进到 target_tokens 仍需新分配的逻辑页号列表与数量。
    [[nodiscard]] std::vector<std::size_t> missing_slot_indices(std::size_t confirmed_tokens, std::size_t target_tokens,
                                                                std::size_t page_size) const;
    [[nodiscard]] std::size_t missing_slots(std::size_t confirmed_tokens, std::size_t target_tokens,
                                            std::size_t page_size) const;
    // 将新分配的独占物理页按序填入当前缺口槽位。
    void fill_missing(std::size_t confirmed_tokens, std::size_t target_tokens, std::size_t page_size,
                      std::span<SlotPages> allocated);
    // 在确认进度推进到 confirmed_tokens 后裁剪不再需要的物理页并返回待释放列表。
    [[nodiscard]] SlotPages trim(std::size_t confirmed_tokens, std::size_t page_size);
    // 交出并清空本组持有的全部物理页，用于请求结束或取消时统一归还。
    [[nodiscard]] SlotPages take_all_pages();

    [[nodiscard]] std::size_t slot_base() const;
    [[nodiscard]] std::size_t slot_count() const;
    [[nodiscard]] std::span<const PhysicalPage> slot(std::size_t logical_idx) const;
    [[nodiscard]] std::span<const PhysicalPage> restore_from() const;
    [[nodiscard]] std::size_t restore_end() const;
    [[nodiscard]] SlotPages replace_slot(std::size_t logical_idx, SlotPages new_pages);
    [[nodiscard]] SlotPages install_slot(std::size_t logical_idx, SlotPages new_pages);
    [[nodiscard]] SlotPages replace_restore_from(SlotPages new_pages);
    // 规划与提交单步可选扩展（Full/SWA 为空操作，LinearState 为 Prefill 导出或 Decode COW 轮转）。
    [[nodiscard]] StepExtraPlan plan_step_extra(std::size_t begin, std::size_t end, std::size_t page_size,
                                                bool is_prefill) const;
    void commit_step_extra(std::size_t begin, std::size_t end, const StepExtraPlan& plan, SlotPages allocated);
    [[nodiscard]] StepExport step_export(std::size_t begin, std::size_t end) const;
    [[nodiscard]] std::vector<ConfirmedSnapshot> take_confirmed_snapshots(std::size_t prev_confirmed,
                                                                          std::size_t confirmed_tokens,
                                                                          std::size_t page_size, bool is_terminal);
    // Decode 阶段无需再次 prepare 的最高覆盖终点与下次需要 confirm 的触发终点（按组件规则统一上报）。
    [[nodiscard]] std::size_t decode_prepared_until(std::size_t confirmed_tokens, std::size_t page_size) const;
    [[nodiscard]] std::size_t decode_confirm_at(std::size_t confirmed_tokens, std::size_t page_size) const;
    [[nodiscard]] bool has_pending_step_export() const;

private:
    friend class CacheGroup;
    using State = std::variant<detail::FullRequestKV, detail::SwaRequestKV, detail::LinearStateRequestKV>;
    explicit GroupKV(State state) : state_(std::move(state)) {}

    State state_;
};

class CacheGroup {
public:
    // 创建依赖全部历史 KV 页的 Full Attention 组。
    static CacheGroup full();
    // 按恢复所需的窗口长度创建 SWA 组，单位为 token；extra_query_tokens 用于 MTP Draft 前瞻备槽。
    static CacheGroup swa(std::size_t window_tokens, std::size_t extra_query_tokens = 0);
    // 按可保存快照的 token 间隔与保留策略创建 KDA 组（checkpoint_interval == 0 表示关闭快照发布）。
    static CacheGroup kda(std::size_t checkpoint_interval,
                          DecodeSnapshotMode decode_mode = DecodeSnapshotMode::LatestOnly,
                          std::size_t export_align = 1, bool use_mtp_decode = false);

    // 启动期统一覆写运行态策略（KDA 快照/MTP 模式与 SWA 前瞻余量，Full 为空操作，零外部类型分支）。
    void configure_runtime(std::size_t checkpoint_interval, DecodeSnapshotMode decode_mode, std::size_t export_align,
                           std::size_t page_size, std::size_t swa_extra_query_tokens = 0, bool use_mtp_decode = false);

    // 判断恢复时是否要求从序列起点到当前页连续就绪。
    bool needs_full_prefix() const {
        return std::visit([](const auto& rule) { return rule.needs_full_prefix; }, rule_);
    }
    // 判断发布子页时是否需要阻止直接父页被提前淘汰。
    bool protects_parent() const {
        return std::visit([](const auto& rule) { return rule.protects_parent; }, rule_);
    }
    // 判断整页写满确认后是否可直接原地发布请求工作槽（Full/SWA 可直接发布，KDA 可写槽不原地发布）。
    bool publishes_working_slot() const {
        return std::visit([](const auto& rule) { return rule.publishes_working_slot; }, rule_);
    }
    // 检查候选页末是否符合本组的发布规则。
    bool can_publish(std::size_t end) const;
    // 返回本组发布对齐步长（单位 token；0 表示关闭前缀发布）。
    std::size_t publish_interval(std::size_t page_size) const {
        return std::visit([page_size](const auto& rule) { return rule.publish_interval(page_size); }, rule_);
    }
    // 返回恢复此页末所需的连续槽位数，KDA 只需末端快照。
    std::size_t required_pages(std::size_t prefix_pages, std::size_t page_size) const;
    // 由本组规则判断槽位当前是否具备淘汰资格。
    bool can_evict(std::size_t pins, std::size_t children) const;
    // 为单条请求创建与本缓存组对应的运行时槽位账本。
    [[nodiscard]] GroupKV make_request_kv() const;

private:
    using Rule = std::variant<detail::FullGroup, detail::SwaGroup, detail::LinearStateGroup>;
    // 每个缓存组按值持有自己的发布与恢复规则。
    explicit CacheGroup(Rule rule) : rule_(rule) {}

    Rule rule_;
};

}  // namespace laoyao::infer
