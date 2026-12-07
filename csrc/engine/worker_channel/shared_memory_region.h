#pragma once

#include <cstddef>
#include <string>

namespace laoyao::infer {

// 跨进程匿名共享内存段 RAII 封装：Linux 下使用 memfd_create + ftruncate（零 /dev/shm 路径残留）。
class SharedMemoryRegion {
public:
    SharedMemoryRegion() = default;
    ~SharedMemoryRegion();

    SharedMemoryRegion(const SharedMemoryRegion&) = delete;
    SharedMemoryRegion& operator=(const SharedMemoryRegion&) = delete;
    SharedMemoryRegion(SharedMemoryRegion&& other) noexcept;
    SharedMemoryRegion& operator=(SharedMemoryRegion&& other) noexcept;

    [[nodiscard]] static SharedMemoryRegion create(const std::string& name, std::size_t num_bytes);

    [[nodiscard]] int fd() const noexcept { return fd_; }
    [[nodiscard]] std::size_t num_bytes() const noexcept { return num_bytes_; }
    void close() noexcept;

private:
    SharedMemoryRegion(int fd, std::size_t num_bytes) noexcept : fd_(fd), num_bytes_(num_bytes) {}

    int fd_ = -1;
    std::size_t num_bytes_ = 0;
};

}  // namespace laoyao::infer
