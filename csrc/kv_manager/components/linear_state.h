#pragma once

#include "kv_manager/components/slot_types.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace laoyao::infer::detail {

class LinearStateGroup {
public:
    // 状态快照按固定 token 间隔保存，当前用于 KDA；checkpoint_interval == 0 表示关闭快照发布。
    explicit LinearStateGroup(std::size_t checkpoint_interval,
                              DecodeSnapshotMode decode_mode = DecodeSnapshotMode::LatestOnly,
                              std::size_t export_align = 1, bool use_mtp_decode = false)
        : checkpoint_interval_(checkpoint_interval),
          decode_mode_(decode_mode),
          export_align_(export_align),
          use_mtp_decode_(use_mtp_decode) {
        if (export_align_ == 0) throw std::invalid_argument("KDA export_align must be positive");
    }

    static constexpr bool needs_full_prefix = false;
    static constexpr bool protects_parent = false;
    static constexpr bool publishes_working_slot = false;

    std::size_t checkpoint_interval() const { return checkpoint_interval_; }
    DecodeSnapshotMode decode_snapshot_mode() const { return decode_mode_; }
    std::size_t export_align() const { return export_align_; }
    bool use_mtp_decode() const { return use_mtp_decode_; }

    // 启动期按 KVManagerArgs / EngineArgs 覆写快照间隔、Decode 策略与 MTP 模式，并校验对齐约束（fail-fast）。
    void configure_runtime(std::size_t checkpoint_interval, DecodeSnapshotMode decode_mode, std::size_t export_align,
                           std::size_t page_size, std::size_t, bool use_mtp_decode) {
        if (export_align == 0 || page_size == 0) {
            throw std::invalid_argument("KDA export_align and page_size must be positive");
        }
        if (checkpoint_interval > 0) {
            const auto required = std::lcm(page_size, export_align);
            if (checkpoint_interval % required != 0) {
                throw std::invalid_argument("kda_checkpoint_interval must be a multiple of lcm(page_size, export_align)");
            }
        }
        checkpoint_interval_ = checkpoint_interval;
        decode_mode_ = decode_mode;
        export_align_ = export_align;
        use_mtp_decode_ = use_mtp_decode;
    }

    // 页末对齐快照间隔且开启快照发布时允许发布。
    bool can_publish(std::size_t end) const {
        return checkpoint_interval_ > 0 && end > 0 && end % checkpoint_interval_ == 0;
    }
    std::size_t publish_interval(std::size_t) const { return checkpoint_interval_; }
    // 从快照续算只需该位置的一份状态。
    std::size_t required_pages(std::size_t, std::size_t) const { return 1; }
    // 状态快照相互独立，未被 pin 即可淘汰。
    bool can_evict(std::size_t pins, std::size_t) const { return pins == 0; }

private:
    std::size_t checkpoint_interval_;
    DecodeSnapshotMode decode_mode_;
    std::size_t export_align_;
    bool use_mtp_decode_ = false;
};

// 线性状态组（如 KDA）在单条请求上的状态槽：持有一份可写工作槽、可选只读初态源及在途快照/轮转账本。
// Prefill 经算子内顺路导出写快照槽；非 MTP Decode 走双槽 COW 轮转；MTP Decode 挂持久待触发边界快照槽由 GPU 自治顺路导出。
class LinearStateRequestKV {
public:
    explicit LinearStateRequestKV(std::size_t checkpoint_interval = 0,
                                  DecodeSnapshotMode decode_mode = DecodeSnapshotMode::LatestOnly,
                                  std::size_t export_align = 1, bool use_mtp_decode = false)
        : checkpoint_interval_(checkpoint_interval),
          decode_mode_(decode_mode),
          export_align_(export_align),
          use_mtp_decode_(use_mtp_decode) {}

    // 记录只读前缀快照作为首步初态输入源；忽略不超过已确认进度的旧快照，更新到更长前缀时返回旧快照供归还引用。
    PrefixApplyResult apply_prefix(std::size_t end, std::span<const PhysicalPage> pages, std::size_t page_size) {
        if (end == 0 || end % page_size != 0 || pages.empty()) return {};
        if (end <= confirmed_end_ || end < restore_end_) return {};
        if (end == restore_end_ && std::ranges::equal(restore_from_, pages)) return {};
        SlotPages replaced = std::move(restore_from_);
        restore_from_.assign(pages.begin(), pages.end());
        restore_end_ = end;
        return {.retained = true, .replaced = std::move(replaced)};
    }

    // 无论序列多长，运行期硬准入仅需 1 份可写工作槽。
    std::vector<std::size_t> missing_slot_indices(std::size_t, std::size_t target_tokens, std::size_t) const {
        return (target_tokens > 0 && slot_.empty()) ? std::vector<std::size_t>{0} : std::vector<std::size_t>{};
    }

    std::size_t missing_slots(std::size_t, std::size_t target_tokens, std::size_t) const {
        return (target_tokens > 0 && slot_.empty()) ? 1 : 0;
    }

    // 写入刚分配的可写工作槽。
    void fill_missing(std::size_t confirmed_tokens, std::size_t target_tokens, std::size_t page_size,
                      std::span<SlotPages> allocated) {
        if (allocated.size() != missing_slots(confirmed_tokens, target_tokens, page_size)) {
            throw std::invalid_argument("allocated slot count does not match LinearState missing slots");
        }
        if (allocated.empty()) return;
        if (allocated[0].empty()) throw std::invalid_argument("allocated slot pages cannot be empty");
        slot_ = std::move(allocated[0]);
    }

    // 规划本步 [begin, end) 的可选快照导出（Prefill / MTP Decode）或双槽 COW 轮转（非 MTP Decode）；满池由调用方跳过。
    StepExtraPlan plan_step_extra(std::size_t begin, std::size_t end, std::size_t page_size, bool is_prefill) const {
        if (checkpoint_interval_ == 0 || slot_.empty() || end <= begin || page_size == 0) return {};

        if (!is_prefill) {
            if (decode_mode_ == DecodeSnapshotMode::Off) return {};
            if (use_mtp_decode_) {
                if (!pending_decode_ckpt_.pages.empty()) return {};
                const auto next_ckpt = ((confirmed_end_ / checkpoint_interval_) + 1) * checkpoint_interval_;
                if (end < next_ckpt || next_ckpt <= last_published_end_ || next_ckpt % page_size != 0) return {};
                return {StepExtraPlan::Kind::DecodeExport, next_ckpt};
            }
            // 非 MTP Decode：跨对齐边界（begin % checkpoint_interval == 0）时做双槽 COW 轮转。
            if (begin == 0 || begin % checkpoint_interval_ != 0 || begin % page_size != 0) return {};
            if (!restore_from_.empty()) return {};
            if (begin <= last_published_end_ || has_pending_snapshot(begin)) return {};
            return {StepExtraPlan::Kind::WorkingRotate, begin};
        }

        // Prefill 路径：算子内顺路导出（chunk 覆盖对齐边界且 chunk 内偏移满足 export_align）。
        const auto ckpt_end = (end / checkpoint_interval_) * checkpoint_interval_;
        if (ckpt_end <= begin || ckpt_end <= last_published_end_ || ckpt_end % page_size != 0) return {};
        const auto offset = ckpt_end - begin;
        if (offset % export_align_ != 0 || has_pending_snapshot(ckpt_end)) return {};
        return {StepExtraPlan::Kind::PrefillExport, ckpt_end};
    }

    // 提交已预留的可选快照槽：Prefill 记入在途导出表；MTP Decode 挂持久边界槽；非 MTP Decode 轮转 working->restore_from。
    void commit_step_extra(std::size_t begin, std::size_t end, const StepExtraPlan& plan, SlotPages allocated) {
        if (plan.kind == StepExtraPlan::Kind::None) return;
        if (allocated.empty()) throw std::invalid_argument("allocated extra slot cannot be empty");
        if (plan.kind == StepExtraPlan::Kind::PrefillExport) {
            pending_exports_.push_back({begin, end, plan.snapshot_end, std::move(allocated)});
            return;
        }
        if (plan.kind == StepExtraPlan::Kind::DecodeExport) {
            pending_decode_ckpt_ = {plan.snapshot_end, std::move(allocated)};
            return;
        }
        if (plan.kind == StepExtraPlan::Kind::WorkingRotate) {
            restore_from_ = std::exchange(slot_, std::move(allocated));
            restore_end_ = plan.snapshot_end;
            pending_rotation_publish_ = true;
        }
    }

    // 供 KvDeltaPlanner 按当前步区间 (begin, end) 提取快照导出指令（绝对位置 checkpoint_pos）。
    StepExport step_export(std::size_t begin, std::size_t end) const {
        for (const auto& item : pending_exports_) {
            if (item.begin == begin && item.end == end) {
                return {item.snapshot_end, item.pages};
            }
        }
        if (!pending_decode_ckpt_.pages.empty()) {
            return {pending_decode_ckpt_.target_pos, pending_decode_ckpt_.pages};
        }
        return {};
    }

    // 在 GPU 确认进度达到 confirmed_tokens 后提取所有已就绪快照（含终态精确边界直出）。
    std::vector<ConfirmedSnapshot> take_confirmed_snapshots(std::size_t, std::size_t confirmed_tokens,
                                                            std::size_t page_size, bool is_terminal) {
        std::vector<ConfirmedSnapshot> ready;
        if (checkpoint_interval_ == 0) return ready;

        auto exp_it = pending_exports_.begin();
        while (exp_it != pending_exports_.end()) {
            if (exp_it->snapshot_end <= confirmed_tokens) {
                last_published_end_ = std::max(last_published_end_, exp_it->snapshot_end);
                ready.push_back({exp_it->snapshot_end, std::move(exp_it->pages), false, true});
                exp_it = pending_exports_.erase(exp_it);
            } else {
                ++exp_it;
            }
        }

        const bool replace_prev = decode_mode_ == DecodeSnapshotMode::LatestOnly;
        if (!pending_decode_ckpt_.pages.empty() && pending_decode_ckpt_.target_pos <= confirmed_tokens) {
            last_published_end_ = std::max(last_published_end_, pending_decode_ckpt_.target_pos);
            ready.push_back(
                {pending_decode_ckpt_.target_pos, std::move(pending_decode_ckpt_.pages), replace_prev, true});
            pending_decode_ckpt_ = {};
        }

        if (pending_rotation_publish_ && !restore_from_.empty() && restore_end_ <= confirmed_tokens) {
            pending_rotation_publish_ = false;
            last_published_end_ = std::max(last_published_end_, restore_end_);
            ready.push_back({restore_end_, restore_from_, replace_prev, false});
        }

        // 恰好在对齐边界结束且未派发下一步轮转时，直接原地发布当前工作槽（MTP Deferred 模式下工作槽延迟折叠，仅通过显式 DecodeExport 发布）。
        if (is_terminal && !use_mtp_decode_ && decode_mode_ != DecodeSnapshotMode::Off && !slot_.empty() &&
            confirmed_tokens > 0 && confirmed_tokens % checkpoint_interval_ == 0 && confirmed_tokens % page_size == 0 &&
            confirmed_tokens > last_published_end_ && confirmed_tokens > restore_end_) {
            last_published_end_ = confirmed_tokens;
            ready.push_back({confirmed_tokens, slot_, replace_prev, false});
        }
        return ready;
    }

    // 推进已确认进度；严格跨过快照位置后，首步或轮转步已读完只读初态，归还 restore_from_ 物理引用。
    SlotPages trim(std::size_t confirmed_tokens, std::size_t) {
        confirmed_end_ = std::max(confirmed_end_, confirmed_tokens);
        if (restore_from_.empty() || confirmed_end_ <= restore_end_) return {};
        SlotPages freed = std::move(restore_from_);
        restore_from_.clear();
        restore_end_ = 0;
        return freed;
    }

    // 交出可写工作槽、尚未释放的只读初态源及未确认导出槽并清空自身。
    SlotPages take_all_pages() {
        SlotPages out = std::move(slot_);
        out.insert(out.end(), restore_from_.begin(), restore_from_.end());
        for (auto& exp : pending_exports_) {
            out.insert(out.end(), exp.pages.begin(), exp.pages.end());
        }
        out.insert(out.end(), pending_decode_ckpt_.pages.begin(), pending_decode_ckpt_.pages.end());
        slot_.clear();
        restore_from_.clear();
        pending_exports_.clear();
        pending_decode_ckpt_ = {};
        restore_end_ = 0;
        pending_rotation_publish_ = false;
        return out;
    }

    std::size_t slot_base() const { return 0; }
    std::size_t slot_count() const { return slot_.empty() ? 0 : 1; }
    std::span<const PhysicalPage> slot(std::size_t logical_idx) const {
        return logical_idx == 0 ? std::span<const PhysicalPage>(slot_) : std::span<const PhysicalPage>{};
    }
    std::span<const PhysicalPage> restore_from() const { return restore_from_; }
    std::size_t restore_end() const { return restore_end_; }
    SlotPages replace_slot(std::size_t, SlotPages) {
        throw std::logic_error("LinearStateRequestKV prefix promotion uses replace_restore_from");
    }
    // 安装远端交接的活工作槽（同时清空不再需要的只读初态 restore_from），返回待归还的旧物理页。
    SlotPages install_slot(std::size_t logical_idx, SlotPages new_pages) {
        if (logical_idx != 0 || new_pages.empty()) {
            throw std::invalid_argument("LinearStateRequestKV install_slot requires logical_idx == 0 and non-empty pages");
        }
        SlotPages replaced = std::exchange(slot_, std::move(new_pages));
        if (!restore_from_.empty()) {
            replaced.insert(replaced.end(), restore_from_.begin(), restore_from_.end());
            restore_from_.clear();
            restore_end_ = 0;
        }
        if (!pending_decode_ckpt_.pages.empty()) {
            replaced.insert(replaced.end(), pending_decode_ckpt_.pages.begin(), pending_decode_ckpt_.pages.end());
            pending_decode_ckpt_ = {};
        }
        pending_rotation_publish_ = false;
        return replaced;
    }
    SlotPages replace_restore_from(SlotPages new_pages) {
        if (restore_from_.empty() || new_pages.empty()) {
            throw std::logic_error("LinearStateRequestKV replace_restore_from requires existing restore_from");
        }
        return std::exchange(restore_from_, std::move(new_pages));
    }
    std::size_t decode_prepared_until(std::size_t, std::size_t) const {
        if (slot_.empty()) return 0;
        if (checkpoint_interval_ == 0 || decode_mode_ == DecodeSnapshotMode::Off) {
            return std::numeric_limits<std::size_t>::max();
        }
        if (use_mtp_decode_) {
            if (!pending_decode_ckpt_.pages.empty()) return std::numeric_limits<std::size_t>::max();
            const auto next_ckpt = ((confirmed_end_ / checkpoint_interval_) + 1) * checkpoint_interval_;
            return next_ckpt - 1;
        }
        if (!restore_from_.empty()) return std::numeric_limits<std::size_t>::max();
        const auto min_begin = std::max<std::size_t>(confirmed_end_, last_published_end_ + 1);
        return ((min_begin + checkpoint_interval_ - 1) / checkpoint_interval_) * checkpoint_interval_;
    }
    std::size_t decode_confirm_at(std::size_t confirmed_tokens, std::size_t) const {
        auto next = std::numeric_limits<std::size_t>::max();
        for (const auto& exp : pending_exports_) next = std::min(next, exp.snapshot_end);
        if (!pending_decode_ckpt_.pages.empty()) next = std::min(next, pending_decode_ckpt_.target_pos);
        if (pending_rotation_publish_ && !restore_from_.empty()) {
            next = std::min(next, restore_end_);
        } else if (!restore_from_.empty()) {
            next = std::min(next, restore_end_ + 1);
        }
        if (checkpoint_interval_ > 0 && decode_mode_ != DecodeSnapshotMode::Off) {
            next = std::min(next, (confirmed_tokens / checkpoint_interval_ + 1) * checkpoint_interval_);
        }
        return next;
    }
    bool has_pending_step_export() const { return !pending_exports_.empty(); }

private:
    struct PendingExport {
        std::size_t begin = 0;
        std::size_t end = 0;
        std::size_t snapshot_end = 0;
        SlotPages pages;
    };
    struct PendingDecodeCheckpoint {
        std::size_t target_pos = 0;
        SlotPages pages;
    };

    bool has_pending_snapshot(std::size_t snapshot_end) const {
        if (pending_rotation_publish_ && restore_end_ == snapshot_end) return true;
        if (!pending_decode_ckpt_.pages.empty() && pending_decode_ckpt_.target_pos == snapshot_end) return true;
        return std::ranges::any_of(pending_exports_,
                                   [snapshot_end](const auto& item) { return item.snapshot_end == snapshot_end; });
    }

    std::size_t checkpoint_interval_ = 0;
    DecodeSnapshotMode decode_mode_ = DecodeSnapshotMode::LatestOnly;
    std::size_t export_align_ = 1;
    bool use_mtp_decode_ = false;
    SlotPages slot_;
    SlotPages restore_from_;
    std::size_t restore_end_ = 0;
    std::size_t confirmed_end_ = 0;
    std::size_t last_published_end_ = 0;
    bool pending_rotation_publish_ = false;
    std::vector<PendingExport> pending_exports_;
    PendingDecodeCheckpoint pending_decode_ckpt_;
};

}  // namespace laoyao::infer::detail
