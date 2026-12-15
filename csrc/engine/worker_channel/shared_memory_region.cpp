#include "engine/worker_channel/shared_memory_region.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#ifdef __linux__
#include <linux/memfd.h>
#include <sys/syscall.h>
#endif

namespace laoyao::infer {
namespace {

constexpr std::size_t kHugePage2MB = std::size_t{2} << 20;
constexpr std::size_t kHugePage1GB = std::size_t{1} << 30;

#ifdef __linux__
#ifdef MADV_POPULATE_WRITE
constexpr int kMadvPopulateWrite = MADV_POPULATE_WRITE;
#else
constexpr int kMadvPopulateWrite = 23;
#endif
#ifdef MADV_DONTFORK
constexpr int kMadvDontFork = MADV_DONTFORK;
#else
constexpr int kMadvDontFork = 10;
#endif
#ifdef MADV_DONTDUMP
constexpr int kMadvDontDump = MADV_DONTDUMP;
#else
constexpr int kMadvDontDump = 16;
#endif
constexpr std::size_t kMinBytesPerPrefaultThread = std::size_t{64} << 20;  // 64 MiB
constexpr std::size_t kMaxPrefaultThreads = 16;
constexpr unsigned long kMpolBind = 2UL;
constexpr unsigned long kMpolMfStrict = 1UL;

std::size_t round_up(std::size_t value, std::size_t align) {
    if (value > std::numeric_limits<std::size_t>::max() - (align - 1)) {
        throw std::overflow_error("SharedMemoryRegion size overflow during hugepage alignment");
    }
    return ((value + align - 1) / align) * align;
}

void prefault_region(int fd, std::size_t alloc_bytes, std::size_t page_size, bool is_hugetlb, int numa_node) {
    void* base = ::mmap(nullptr, alloc_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        throw std::runtime_error(std::string("mmap shared memory region for prefault failed: ") + std::strerror(errno));
    }
    struct UnmapGuard {
        void* addr;
        std::size_t len;
        ~UnmapGuard() { (void)::munmap(addr, len); }
    } guard{base, alloc_bytes};

    if (::madvise(base, alloc_bytes, kMadvDontDump) != 0) {
        throw std::runtime_error(std::string("madvise(MADV_DONTDUMP) failed: ") + std::strerror(errno));
    }
    if (::madvise(base, alloc_bytes, kMadvDontFork) != 0) {
        throw std::runtime_error(std::string("madvise(MADV_DONTFORK) failed: ") + std::strerror(errno));
    }

    if (numa_node >= 0) {
        const std::size_t bits_per_word = sizeof(unsigned long) * 8;
        const std::size_t word_idx = static_cast<std::size_t>(numa_node) / bits_per_word;
        std::vector<unsigned long> nodemask(word_idx + 1, 0UL);
        nodemask[word_idx] = 1UL << (static_cast<std::size_t>(numa_node) % bits_per_word);
        const unsigned long maxnode = static_cast<unsigned long>(numa_node) + 2UL;
        if (::syscall(SYS_mbind, base, alloc_bytes, kMpolBind, nodemask.data(), maxnode, kMpolMfStrict) != 0) {
            throw std::runtime_error("mbind(MPOL_BIND, numa_node=" + std::to_string(numa_node) +
                                     ") failed: " + std::strerror(errno));
        }
    }

    const std::size_t total_pages = (alloc_bytes + page_size - 1) / page_size;
    const std::size_t max_threads =
        std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, kMaxPrefaultThreads);
    const std::size_t by_size = (alloc_bytes + kMinBytesPerPrefaultThread - 1) / kMinBytesPerPrefaultThread;
    const std::size_t num_threads = std::min({max_threads, total_pages, by_size});

    auto* bytes = static_cast<std::uint8_t*>(base);
    std::atomic<int> first_err{0};
    auto prefault_slice = [bytes, alloc_bytes, page_size, is_hugetlb, &first_err](std::size_t p_begin,
                                                                                 std::size_t p_end) {
        if (is_hugetlb) {
            // hugetlbfs MAP_SHARED 已在 mmap 阶段完成大页预留（不足时直接 ENOMEM 失败，不会 SIGBUS）；
            // 直接按大页步长写触页可绕开 hugetlbfs 上 madvise(MADV_POPULATE_WRITE) 的内核锁串行化。
            auto* vbytes = static_cast<volatile std::uint8_t*>(bytes);
            for (std::size_t p = p_begin; p < p_end; ++p) vbytes[p * page_size] = 0;
            return;
        }
        const std::size_t offset = p_begin * page_size;
        const std::size_t end = std::min(alloc_bytes, p_end * page_size);
        if (offset < end && ::madvise(bytes + offset, end - offset, kMadvPopulateWrite) != 0) {
            int expected = 0;
            first_err.compare_exchange_strong(expected, errno, std::memory_order_relaxed);
        }
    };

    if (num_threads == 1) {
        prefault_slice(0, total_pages);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(num_threads);
        for (std::size_t t = 0; t < num_threads; ++t) {
            const std::size_t p_begin = (total_pages * t) / num_threads;
            const std::size_t p_end = (total_pages * (t + 1)) / num_threads;
            if (p_begin < p_end) workers.emplace_back(prefault_slice, p_begin, p_end);
        }
        for (auto& w : workers) w.join();
    }

    const int err = first_err.load(std::memory_order_relaxed);
    if (err != 0) {
        throw std::runtime_error(std::string("madvise(MADV_POPULATE_WRITE) failed: ") + std::strerror(err));
    }
}
#endif

}  // namespace

SharedMemoryRegion::~SharedMemoryRegion() { close(); }

SharedMemoryRegion::SharedMemoryRegion(SharedMemoryRegion&& other) noexcept
    : fd_(std::exchange(other.fd_, -1)),
      num_bytes_(std::exchange(other.num_bytes_, 0)),
      page_size_(std::exchange(other.page_size_, 0)) {}

SharedMemoryRegion& SharedMemoryRegion::operator=(SharedMemoryRegion&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = std::exchange(other.fd_, -1);
        num_bytes_ = std::exchange(other.num_bytes_, 0);
        page_size_ = std::exchange(other.page_size_, 0);
    }
    return *this;
}

void SharedMemoryRegion::close() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    num_bytes_ = 0;
    page_size_ = 0;
}

SharedMemoryRegion SharedMemoryRegion::create(const std::string& name,
                                              std::size_t num_bytes,
                                              std::size_t hugepage_bytes,
                                              int numa_node) {
    if (num_bytes == 0) throw std::invalid_argument("SharedMemoryRegion num_bytes must be positive");
    if (hugepage_bytes != 0 && hugepage_bytes != kHugePage2MB && hugepage_bytes != kHugePage1GB) {
        throw std::invalid_argument("SharedMemoryRegion hugepage_bytes must be 0, 2MB, or 1GB");
    }

    const long os_page = ::sysconf(_SC_PAGESIZE);
    std::size_t page_size = (os_page > 0) ? static_cast<std::size_t>(os_page) : 4096;
    std::size_t alloc_bytes = num_bytes;
    int fd = -1;
#ifdef __linux__
    unsigned int flags = MFD_CLOEXEC;
    if (hugepage_bytes != 0) {
        flags |= MFD_HUGETLB | (hugepage_bytes == kHugePage2MB ? MFD_HUGE_2MB : MFD_HUGE_1GB);
        page_size = hugepage_bytes;
        alloc_bytes = round_up(num_bytes, hugepage_bytes);
    }
    fd = ::memfd_create(name.empty() ? "laoyao_kv_shm" : name.c_str(), flags);
    if (fd < 0) {
        throw std::runtime_error(std::string("memfd_create failed: ") + std::strerror(errno));
    }
#else
    if (hugepage_bytes != 0) {
        throw std::runtime_error("HugeTLB shared memory is only supported on Linux");
    }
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

    if (::ftruncate(fd, static_cast<off_t>(alloc_bytes)) != 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error(std::string("ftruncate shared memory region failed: ") + std::strerror(err));
    }

    SharedMemoryRegion region(fd, alloc_bytes, page_size);
#ifdef __linux__
    prefault_region(region.fd(), alloc_bytes, page_size, hugepage_bytes != 0, numa_node);
#else
    (void)numa_node;
#endif
    return region;
}

}  // namespace laoyao::infer
