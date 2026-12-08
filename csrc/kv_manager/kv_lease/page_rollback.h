#pragma once

#include "kv_manager/types/physical_page.h"

#include <functional>
#include <span>

namespace laoyao::infer::detail {

// 租约（PendingKV / MigrationLease）共用的物理页回滚弱引用桥接：
// 保证租约晚于 KVManager 销毁时析构绝不悬空，正常存活时析构自动归还预领物理页引用。
struct PageRollbackBridge {
    std::function<void(std::span<const PhysicalPage>)> release_pages;
};

}  // namespace laoyao::infer::detail
