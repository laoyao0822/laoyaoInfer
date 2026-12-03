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

    // 传入从起点开始的 token 序列，已有页的输入须与链一致，仅计算新增整页。
    void extend(std::span<const std::int32_t> tokens);
    // 返回一个逻辑页容纳的 token 数。
    std::size_t page_size() const { return page_size_; }
    // 借用按页顺序排列的哈希，追加新页后应重新取得视图。
    std::span<const BlockHash> pages() const { return pages_; }

private:
    std::size_t page_size_;
    BlockHash root_;
    std::vector<BlockHash> pages_;
};

}  // namespace laoyao::infer
