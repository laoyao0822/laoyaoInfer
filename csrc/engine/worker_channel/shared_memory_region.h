#pragma once

#include <cstddef>
#include <string>

namespace laoyao::infer {

// 跨进程匿名共享内存段 RAII 封装：Linux 下使用 memfd_create（可选 2MB/1GB HugeTLB）+ ftruncate + 单次多线程预触页。
class SharedMemoryRegion {
public:
    SharedMemoryRegion() = default;
    ~SharedMemoryRegion();

    SharedMemoryRegion(const SharedMemoryRegion&) = delete;
    SharedMemoryRegion& operator=(const SharedMemoryRegion&) = delete;
    SharedMemoryRegion(SharedMemoryRegion&& other) noexcept;
    SharedMemoryRegion& operator=(SharedMemoryRegion&& other) noexcept;

    // hugepage_bytes == 0 使用 OS 常规页；2 MiB / 1 GiB 强制使用 Linux HugeTLB 并将底层大小向上对齐至大页倍数（禁止静默降级）。
    // numa_node >= 0 时在 Linux 下通过 mbind(MPOL_BIND) 将触页绑定到目标 NUMA 节点。
    [[nodiscard]] static SharedMemoryRegion create(const std::string& name,
                                                   std::size_t num_bytes,
                                                   std::size_t hugepage_bytes = 0,
                                                   int numa_node = -1);

    [[nodiscard]] int fd() const noexcept { return fd_; }
    [[nodiscard]] std::size_t num_bytes() const noexcept { return num_bytes_; }
    [[nodiscard]] std::size_t page_size() const noexcept { return page_size_; }
    void close() noexcept;

private:
    SharedMemoryRegion(int fd, std::size_t num_bytes, std::size_t page_size) noexcept
        : fd_(fd), num_bytes_(num_bytes), page_size_(page_size) {}

    int fd_ = -1;
    std::size_t num_bytes_ = 0;
    std::size_t page_size_ = 0;
};

}  // namespace laoyao::infer
