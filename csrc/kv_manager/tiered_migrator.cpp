#include "kv_manager/tiered_migrator.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace laoyao::infer {
namespace {

template <class Fn>
void for_each_request_slot(const RequestKV& req, Fn&& fn) {
    for (std::size_t g = 0; g < req.groups.size(); ++g) {
        if (const auto rf = req.groups[g].restore_from(); !rf.empty()) {
            fn(g, req.groups[g].restore_end() / req.page_size() - 1, rf, true);
            continue;
        }
        const auto base = req.groups[g].slot_base();
        const auto end = base + req.groups[g].slot_count();
        for (std::size_t idx = base; idx < end; ++idx) {
            if (const auto sp = req.groups[g].slot(idx); !sp.empty()) fn(g, idx, sp, false);
        }
    }
}

}  // namespace

TieredMigrator::TieredMigrator(KVAllocator& allocator, PrefixManager& prefixes, PoolReserver& reserver,
                               std::shared_ptr<detail::PageRollbackBridge> rollback, KVObserver* observer)
    : allocator_(allocator),
      prefixes_(prefixes),
      reserver_(reserver),
      observer_(observer),
      rollback_(std::move(rollback)) {}

bool TieredMigrator::has_host_dram(std::span<const PhysicalPage> pages) const {
    return std::ranges::any_of(pages, [this](const PhysicalPage& p) {
        return allocator_.tier(p.pool_id) == PoolTier::HostDRAM;
    });
}

std::vector<TieredMigrator::PromoteSlot> TieredMigrator::collect_promotions(
    const RequestKV& req, std::span<std::size_t> promote_counts) const {
    std::vector<PromoteSlot> slots;
    for_each_request_slot(req, [&](std::size_t g, std::size_t idx, std::span<const PhysicalPage> pages, bool is_rf) {
        if (reserver_.is_host_primary(g)) return;
        if (has_host_dram(pages)) {
            slots.push_back({g, idx, is_rf});
            ++promote_counts[g];
        }
    });
    return slots;
}

void TieredMigrator::commit_promotions(RequestKV& req, std::span<const PromoteSlot> slots, ReservationId reservation,
                                       std::span<const std::vector<PoolId>> per_group_pools,
                                       std::vector<std::shared_ptr<const MigrationLease>>& out) {
    const auto chain_pages = req.chain.pages();
    // 先为仍留在 HBM 的前缀槽独立保活 pin，并为待升迁 DRAM 槽各自取得 src_pin，再释放整体 grant.pin，
    // 保证无并发读时 Promote 租约可独占 relocate 回热 HBM，同时已命中的 HBM 槽不被误降级。
    if (req.grant.pin) {
        for_each_request_slot(req, [&](std::size_t g, std::size_t idx, std::span<const PhysicalPage> pages, bool) {
            if (has_host_dram(pages) || idx >= chain_pages.size() || req.published_pins[g].contains(idx)) return;
            if (auto pin = prefixes_.pin_ready({chain_pages[idx], g}); pin.size() > 0) {
                req.published_pins[g].emplace(idx, std::move(pin));
            }
        });
    }

    std::vector<PrefixPin> src_pins;
    src_pins.reserve(slots.size());
    for (const auto& ps : slots) {
        if (ps.page_idx >= chain_pages.size()) {
            throw std::out_of_range("Promote slot page_idx exceeds prefix hash chain length");
        }
        auto pin = prefixes_.pin_ready({chain_pages[ps.page_idx], ps.group_id});
        if (pin.size() != 1) throw std::logic_error("DRAM prefix slot disappeared before Promote");
        src_pins.push_back(std::move(pin));
    }
    req.grant.pin.reset();

    for (std::size_t i = 0; i < slots.size(); ++i) {
        const auto& ps = slots[i];
        SlotPages dst_pages = reserver_.acquire_slot(
            reserver_.slot_pools(ps.group_id, per_group_pools[ps.group_id], ps.page_idx), reservation);
        std::vector<PhysicalPage> dst_copy(dst_pages.begin(), dst_pages.end());
        // Promote 租约与 RequestKV 各自独立持有目标 HBM 页引用（零额外显存），保证跨步异步回执在请求提前退场时仍保活。
        reserver_.acquire_pages(dst_copy);
        SlotPages old_src = ps.is_restore_from
                                ? req.groups[ps.group_id].replace_restore_from(std::move(dst_pages))
                                : req.groups[ps.group_id].replace_slot(ps.page_idx, std::move(dst_pages));
        // 释放请求侧 DRAM 引用；源 DRAM 页继续由 Promote 租约的 src_pin 经 PrefixIndex 保活至 H2D 完成。
        reserver_.release_pages(old_src);
        const PrefixKey key{chain_pages[ps.page_idx], ps.group_id};
        out.push_back(std::shared_ptr<MigrationLease>(new MigrationLease(
            next_migration_id_++, MigrationLease::Kind::Promote, key, std::move(src_pins[i]), std::move(old_src),
            std::move(dst_copy), rollback_)));
    }
}

void TieredMigrator::apply_watermark(std::vector<std::shared_ptr<const MigrationLease>>& out) {
    const auto metas = allocator_.metas();
    const auto group_count = prefixes_.group_count();
    for (std::size_t g = 0; g < group_count; ++g) {
        const auto caps = allocator_.capacities();
        const auto decision = prefixes_.plan_watermark(g, caps, metas);
        if (decision.empty()) continue;

        for (const auto& drop : decision.drops) {
            if (auto evicted = prefixes_.evict_key({drop.key, g})) {
                if (observer_ && !evicted->pages.empty()) observer_->on_watermark_drop(evicted->pages.size());
                reserver_.release_pages(evicted->pages);
            }
        }

        for (const auto& demote : decision.demotions) {
            if (demote.dst_pools.empty()) continue;
            const PrefixKey key{demote.key, g};
            auto src_pin = prefixes_.pin_for_migration(key);
            if (src_pin.size() != 1) continue;

            std::vector<std::size_t> counts(allocator_.pool_count(), 0);
            bool valid_dst = true;
            for (const PoolId dst_pool : demote.dst_pools) {
                if (dst_pool >= counts.size()) {
                    valid_dst = false;
                    break;
                }
                ++counts[dst_pool];
            }
            if (!valid_dst) continue;

            const auto reservation = allocator_.try_reserve(counts);
            if (!reservation) continue;  // 目标池余量不足，src_pin 离开作用域自动归还。

            std::vector<PhysicalPage> dst_pages = reserver_.acquire_slot(demote.dst_pools, *reservation);
            std::vector<PhysicalPage> src_pages(src_pin[0].pages.begin(), src_pin[0].pages.end());
            out.push_back(std::shared_ptr<MigrationLease>(new MigrationLease(
                next_migration_id_++, MigrationLease::Kind::Demote, key, std::move(src_pin), std::move(src_pages),
                std::move(dst_pages), rollback_)));
        }
    }
}

bool TieredMigrator::settle(const kv::MigrationCompletion& completion) {
    const auto& lease = completion.lease;
    if (!lease || lease->state_ != MigrationLease::State::Pending || lease->rollback_.lock() != rollback_) {
        return false;
    }
    if (!completion.success) {
        lease->abort();
        return true;
    }
    if (lease->kind_ == MigrationLease::Kind::Promote) {
        if (auto old_dram = prefixes_.relocate(lease->src_pin_, lease->dst_pages_)) {
            reserver_.release_pages(*old_dram);
        } else {
            PrefixManager::unpin(lease->src_pin_);
            reserver_.release_pages(lease->dst_pages_);
        }
        lease->state_ = MigrationLease::State::Committed;
        lease->rollback_.reset();
        if (observer_ && !lease->dst_pages_.empty()) observer_->on_dram_promote(lease->dst_pages_.size());
        return true;
    }

    auto old_pages = prefixes_.relocate(lease->src_pin_, lease->dst_pages_);
    if (!old_pages) {
        // 拷贝中途被新请求命中变热（pins > 1）：拒绝迁址并自动退回预领目标页与自身 pin。
        lease->abort();
        return false;
    }
    lease->state_ = MigrationLease::State::Committed;
    lease->rollback_.reset();
    if (observer_ && !lease->dst_pages_.empty()) observer_->on_watermark_demote(lease->dst_pages_.size());
    reserver_.release_pages(*old_pages);
    return true;
}

}  // namespace laoyao::infer
