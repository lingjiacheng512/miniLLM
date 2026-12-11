#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace minillm {

class BlockAllocator;

class BlockHandle {
public:
    BlockHandle() = default;

    BlockHandle(
        BlockAllocator* allocator,
        std::int64_t block_id
    );

    ~BlockHandle();

    BlockHandle(const BlockHandle& other);
    BlockHandle& operator=(const BlockHandle& other);

    BlockHandle(BlockHandle&& other) noexcept;
    BlockHandle& operator=(BlockHandle&& other) noexcept;

    std::int64_t block_id() const noexcept { return block_id_; }
    bool valid() const noexcept { return allocator_ != nullptr && block_id_ >= 0; }
    explicit operator bool() const noexcept { return valid(); }

    void reset() noexcept;

private:
    BlockAllocator* allocator_ = nullptr;
    std::int64_t block_id_ = -1;
};

class BlockAllocator {
public:
    explicit BlockAllocator(std::size_t num_blocks);

    BlockAllocator(const BlockAllocator&) = delete;
    BlockAllocator& operator=(const BlockAllocator&) = delete;
    BlockAllocator(BlockAllocator&&) = delete;
    BlockAllocator& operator=(BlockAllocator&&) = delete;

    std::optional<std::int64_t> allocate();
    std::optional<std::vector<std::int64_t>> allocate_batch(
        std::size_t count
    );

    BlockHandle allocate_handle();

    void retain(std::int64_t block_id);
    void release(std::int64_t block_id);

    std::size_t ref_count(std::int64_t block_id) const;
    bool is_allocated(std::int64_t block_id) const;
    bool is_shared(std::int64_t block_id) const;

    std::size_t num_blocks() const noexcept { return num_blocks_; }
    std::size_t free_block_count() const noexcept { return free_blocks_.size(); }
    std::size_t used_block_count() const noexcept { return num_blocks_ - free_blocks_.size(); }

private:
    void validate_block_id(std::int64_t block_id) const;

    std::size_t num_blocks_ = 0;
    std::vector<std::int64_t> free_blocks_;
    std::vector<std::size_t> ref_counts_;
};

} // namespace minillm