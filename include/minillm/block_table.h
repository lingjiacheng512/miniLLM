#pragma once

#include <cstdint>
#include <vector>

#include "minillm/block_allocator.h"

namespace minillm {

struct BlockLocation {
    std::int64_t logical_block = -1;
    std::int64_t physical_block = -1;
    std::int64_t block_offset = -1;
};

class BlockTable {
public:
    BlockTable(
        BlockAllocator* allocator,
        std::int64_t block_size
    );

    ~BlockTable() = default;

    BlockTable(const BlockTable&) = delete;
    BlockTable& operator=(const BlockTable&) = delete;

    BlockTable(BlockTable&& other) noexcept;
    BlockTable& operator=(BlockTable&& other) noexcept;

    bool append_tokens(std::int64_t num_new_tokens);

    BlockLocation locate(std::int64_t token_pos) const;
    std::int64_t physical_block_id(std::int64_t logical_block_id) const;
    std::int64_t slot_id(std::int64_t token_pos) const;
    std::vector<std::int64_t> physical_block_ids() const;

    BlockTable fork() const;
    void replace_block(
        std::int64_t logical_block_id,
        BlockHandle new_block
    );

    void clear() noexcept;

    std::int64_t block_size() const noexcept { return block_size_; }
    std::int64_t num_tokens() const noexcept { return num_tokens_; }
    std::int64_t num_blocks() const noexcept {
        return static_cast<std::int64_t>(blocks_.size());
    }
    std::int64_t capacity_tokens() const noexcept {
        return num_blocks() * block_size_;
    }
    bool empty() const noexcept { return num_tokens_ == 0; }

private:
    BlockAllocator* allocator_ = nullptr;
    std::int64_t block_size_ = 0;
    std::int64_t num_tokens_ = 0;
    std::vector<BlockHandle> blocks_;
};

} // namespace minillm