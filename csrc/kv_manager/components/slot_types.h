#pragma once

#include "config/groups/kv_manager_args.h"
#include "kv_manager/types/physical_page.h"

#include <cstddef>
#include <span>
#include <vector>

namespace laoyao::infer {

using SlotPages = std::vector<PhysicalPage>;

// 应用已就绪前缀资源的结果，告知 KVManager 需要增减的请求侧物理引用。
struct PrefixApplyResult {
    bool retained = false;  // 本次传入的 pages 已被本组接管，需增加请求侧物理引用。
    SlotPages replaced;     // 若替换了尚未消费的旧快照，需归还旧快照的物理引用。
    bool operator==(const PrefixApplyResult&) const = default;
};

// 单步可选扩展规划结果（由组件内部决策，KVManager 用剩余余量做 best-effort 预留）。
struct StepExtraPlan {
    enum class Kind { None, PrefillExport, WorkingRotate };
    Kind kind = Kind::None;
    std::size_t snapshot_end = 0;   // 本步将产出或冻结的快照 token 终点。
    std::size_t export_offset = 0;  // PrefillExport 专用：chunk 内 1-based 导出偏移量。
    bool operator==(const StepExtraPlan&) const = default;
};

// 单步 Prefill 顺路导出指令（供 KvDeltaPlanner 按 (begin, end) 提取）。
struct StepExport {
    std::size_t offset = 0;
    std::span<const PhysicalPage> pages{};
};

// 确认计算后由组件产出的待发布只读快照。
struct ConfirmedSnapshot {
    std::size_t end = 0;
    SlotPages pages{};
    bool replace_previous = false;  // 发布后按该请求该组仅保留最新快照（如 latest_only 清理前一个旧快照）。
    bool owns_pages = true;         // true 表示组件已移交物理页所有权；false 表示与工作槽/初态槽共享，发布需加引用。
};

namespace detail {

// 计算覆盖指定 token 数所需的逻辑页数（向上取整，包含未满尾页）。
constexpr std::size_t pages_for_tokens(std::size_t tokens, std::size_t page_size) {
    return tokens == 0 ? 0 : 1 + (tokens - 1) / page_size;
}

}  // namespace detail
}  // namespace laoyao::infer
