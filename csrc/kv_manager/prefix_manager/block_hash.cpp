#include "kv_manager/prefix_manager/block_hash.h"

#include <openssl/sha.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace laoyao::infer {
namespace {

// 对编码后的根键或页键计算 SHA-256 摘要。
BlockHash digest(std::span<const std::uint8_t> data) {
    BlockHash hash;
    if (!SHA256(data.data(), data.size(), hash.data())) throw std::runtime_error("SHA-256 failed");
    return hash;
}

std::uint8_t* write_u32_le(std::uint8_t* out, std::uint32_t v) noexcept {
    for (int shift = 0; shift < 32; shift += 8) *out++ = static_cast<std::uint8_t>(v >> shift);
    return out;
}

std::uint8_t* write_u64_le(std::uint8_t* out, std::uint64_t v) noexcept {
    for (int shift = 0; shift < 64; shift += 8) *out++ = static_cast<std::uint8_t>(v >> shift);
    return out;
}

void validate_spans(std::span<const MultimodalSpan> spans) {
    std::size_t prev_end = 0;
    for (std::size_t i = 0; i < spans.size(); ++i) {
        const auto& s = spans[i];
        if (s.length == 0 || s.offset > std::numeric_limits<std::size_t>::max() - s.length) {
            throw std::invalid_argument("invalid MultimodalSpan length or offset overflow");
        }
        if (i > 0 && s.offset < prev_end) {
            throw std::invalid_argument("MultimodalSpan list must be sorted and non-overlapping");
        }
        prev_end = s.offset + s.length;
    }
}

bool same_prefix_overlaps(std::span<const MultimodalSpan> a, std::span<const MultimodalSpan> b,
                          std::size_t hashed_tokens) {
    std::size_t na = 0;
    while (na < a.size() && a[na].offset < hashed_tokens) ++na;
    std::size_t nb = 0;
    while (nb < b.size() && b[nb].offset < hashed_tokens) ++nb;
    return na == nb && std::equal(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(na), b.begin());
}

}  // namespace

// 将命名空间编码为根哈希，作为第一页计算哈希的起点。
BlockHashChain::BlockHashChain(std::size_t page_size, std::string_view cache_namespace) : page_size_(page_size) {
    if (page_size == 0) throw std::invalid_argument("prefix page size must be positive");
    std::vector<std::uint8_t> bytes{0};
    bytes.insert(bytes.end(), cache_namespace.begin(), cache_namespace.end());
    root_ = digest(bytes);
}

// 从上一次的页末续算哈希，尾页填满后再纳入链中；重叠多模态区间的页以 tag=2 混入内容指纹与相对偏移。
void BlockHashChain::extend(std::span<const std::int32_t> tokens, std::span<const MultimodalSpan> mm_spans) {
    const auto full_pages = tokens.size() / page_size_;
    if (full_pages < pages_.size()) throw std::invalid_argument("a prefix hash chain cannot shrink");
    if (!mm_spans.empty()) {
        validate_spans(mm_spans);
        const auto hashed_tokens = pages_.size() * page_size_;
        if (hashed_tokens > 0 && !same_prefix_overlaps(mm_spans_, mm_spans, hashed_tokens)) {
            throw std::invalid_argument("multimodal spans cannot modify already hashed pages");
        }
        mm_spans_.assign(mm_spans.begin(), mm_spans.end());
    }
    if (full_pages == pages_.size()) return;

    // 不依赖进程或 CPU 字节序：根键 0，纯文本页 1，含重叠多模态区间页 2；整数统一小端编码。
    const std::size_t base_bytes = 1 + root_.size() + page_size_ * sizeof(std::int32_t);
    constexpr std::size_t kOverlapEntryBytes = sizeof(BlockHash) + sizeof(std::int64_t) + sizeof(std::uint64_t);
    std::vector<std::uint8_t> bytes(base_bytes);

    std::size_t span_cursor = 0;
    for (auto page = pages_.size(); page < full_pages; ++page) {
        const auto page_start = page * page_size_;
        const auto page_end = page_start + page_size_;
        while (span_cursor < mm_spans_.size() && mm_spans_[span_cursor].offset + mm_spans_[span_cursor].length <= page_start) {
            ++span_cursor;
        }
        std::size_t overlap_end = span_cursor;
        while (overlap_end < mm_spans_.size() && mm_spans_[overlap_end].offset < page_end) ++overlap_end;
        const auto overlap_count = overlap_end - span_cursor;

        bytes.resize(overlap_count == 0 ? base_bytes : base_bytes + sizeof(std::uint32_t) + overlap_count * kOverlapEntryBytes);
        bytes[0] = overlap_count == 0 ? std::uint8_t{1} : std::uint8_t{2};

        const auto& parent = pages_.empty() ? root_ : pages_.back();
        auto* out = std::copy(parent.begin(), parent.end(), bytes.data() + 1);
        for (auto token : tokens.subspan(page_start, page_size_)) {
            out = write_u32_le(out, static_cast<std::uint32_t>(token));
        }
        if (overlap_count > 0) {
            out = write_u32_le(out, static_cast<std::uint32_t>(overlap_count));
            for (std::size_t i = span_cursor; i < overlap_end; ++i) {
                const auto& span = mm_spans_[i];
                out = std::copy(span.mm_hash.begin(), span.mm_hash.end(), out);
                const auto rel_offset =
                    static_cast<std::int64_t>(span.offset) - static_cast<std::int64_t>(page_start);
                out = write_u64_le(out, static_cast<std::uint64_t>(rel_offset));
                out = write_u64_le(out, static_cast<std::uint64_t>(span.length));
            }
        }
        pages_.push_back(digest(bytes));
    }
}

}  // namespace laoyao::infer
