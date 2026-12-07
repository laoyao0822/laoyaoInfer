#include "engine/worker_channel/shared_memory_region.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>

#ifndef __linux__
#include <atomic>
#endif

namespace laoyao::infer {

SharedMemoryRegion::~SharedMemoryRegion() { close(); }

SharedMemoryRegion::SharedMemoryRegion(SharedMemoryRegion&& other) noexcept
    : fd_(std::exchange(other.fd_, -1)), num_bytes_(std::exchange(other.num_bytes_, 0)) {}

SharedMemoryRegion& SharedMemoryRegion::operator=(SharedMemoryRegion&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = std::exchange(other.fd_, -1);
        num_bytes_ = std::exchange(other.num_bytes_, 0);
    }
    return *this;
}

void SharedMemoryRegion::close() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    num_bytes_ = 0;
}

SharedMemoryRegion SharedMemoryRegion::create(const std::string& name, std::size_t num_bytes) {
    if (num_bytes == 0) throw std::invalid_argument("SharedMemoryRegion num_bytes must be positive");

    int fd = -1;
#ifdef __linux__
    fd = ::memfd_create(name.empty() ? "laoyao_kv_shm" : name.c_str(), MFD_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error(std::string("memfd_create failed: ") + std::strerror(errno));
    }
#else
    static std::atomic<std::uint64_t> seq{0};
    const std::string path =
        "/" + (name.empty() ? std::string("laoyao_kv") : name) + "_" + std::to_string(::getpid()) + "_" +
        std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
    fd = ::shm_open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
        throw std::runtime_error(std::string("shm_open failed: ") + std::strerror(errno));
    }
    (void)::shm_unlink(path.c_str());
    const int flags = ::fcntl(fd, F_GETFD);
    if (flags >= 0) (void)::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
#endif

    if (::ftruncate(fd, static_cast<off_t>(num_bytes)) != 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error(std::string("ftruncate shared memory region failed: ") + std::strerror(err));
    }
    return SharedMemoryRegion(fd, num_bytes);
}

}  // namespace laoyao::infer
