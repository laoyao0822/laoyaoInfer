#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>
#include <vector>

namespace laoyao::infer {

using BlockHash = std::array<std::uint8_t, 32>;

// 轻量多模态区间元数据（48 B/项）：供 BlockHashChain 与跨实例同构前缀哈希使用。
struct MultimodalSpan {
    BlockHash mm_hash{};     // 32 字节 SHA-256 内容指纹
    std::size_t offset = 0;  // 在 prompt_token_ids 中的起始下标
    std::size_t length = 0;  // 占据的连续占位 token 数（必须 > 0）

    bool operator==(const MultimodalSpan&) const = default;
};

// 取摘要开头的字节作为本地散列值，查表时仍以完整的 BlockHash 判断相等。
struct BlockHashHasher {
    std::size_t operator()(const BlockHash& hash) const noexcept {
        std::size_t bucket;
        std::memcpy(&bucket, hash.data(), sizeof(bucket));
        return bucket;
    }
};

class BlockHashChain {
public:
    // 按页大小建链，P、D 用同一命名空间标识兼容的权重、KV 布局和输入上下文。
    BlockHashChain(std::size_t page_size, std::string_view cache_namespace);

    // 传入从起点开始的 token 序列与可选多模态区间（默认空，空视图沿用已绑定区间；已有页不可篡改，仅计算新增整页）。
    void extend(std::span<const std::int32_t> tokens, std::span<const MultimodalSpan> mm_spans = {});
    // 返回一个逻辑页容纳的 token 数。
    std::size_t page_size() const { return page_size_; }
    // 借用按页顺序排列的哈希，追加新页后应重新取得视图。
    std::span<const BlockHash> pages() const { return pages_; }

private:
    std::size_t page_size_;
    BlockHash root_;
    std::vector<BlockHash> pages_;
    std::vector<MultimodalSpan> mm_spans_;
};

}  // namespace laoyao::infer
