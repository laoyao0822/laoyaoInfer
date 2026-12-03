#include "kv_manager/prefix_manager/block_hash.h"

#include <openssl/sha.h>

#include <algorithm>
#include <stdexcept>

namespace laoyao::infer {
namespace {

// 对编码后的根键或页键计算 SHA-256 摘要。
BlockHash digest(std::span<const std::uint8_t> data) {
    BlockHash hash;
    if (!SHA256(data.data(), data.size(), hash.data())) throw std::runtime_error("SHA-256 failed");
    return hash;
}

}  // namespace

// 将命名空间编码为根哈希，作为第一页计算哈希的起点。
BlockHashChain::BlockHashChain(std::size_t page_size, std::string_view cache_namespace) : page_size_(page_size) {
    if (page_size == 0) throw std::invalid_argument("prefix page size must be positive");
    std::vector<std::uint8_t> bytes{0};
    bytes.insert(bytes.end(), cache_namespace.begin(), cache_namespace.end());
    root_ = digest(bytes);
}

// 从上一次的页末续算哈希，尾页填满后再纳入链中。
void BlockHashChain::extend(std::span<const std::int32_t> tokens) {
    const auto full_pages = tokens.size() / page_size_;
    if (full_pages < pages_.size()) throw std::invalid_argument("a prefix hash chain cannot shrink");
    if (full_pages == pages_.size()) return;

    // 不依赖进程或 CPU 字节序：根键以 0 开头，页键以 1 开头，token 按 32 位小端编码。
    std::vector<std::uint8_t> bytes(1 + root_.size() + page_size_ * sizeof(std::int32_t));
    bytes[0] = 1;
    for (auto page = pages_.size(); page < full_pages; ++page) {
        const auto& parent = pages_.empty() ? root_ : pages_.back();
        auto out = std::copy(parent.begin(), parent.end(), bytes.begin() + 1);
        for (auto token : tokens.subspan(page * page_size_, page_size_)) {
            const auto bits = static_cast<std::uint32_t>(token);
            for (int shift = 0; shift < 32; shift += 8) *out++ = static_cast<std::uint8_t>(bits >> shift);
        }
        pages_.push_back(digest(bytes));
    }
}

}  // namespace laoyao::infer
