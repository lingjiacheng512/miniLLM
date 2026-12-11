#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace minillm {

class MemoryPool;

class MemoryBlock {
public:
    MemoryBlock() = default;

    MemoryBlock(
        MemoryPool* pool,
        void* ptr,
        std::size_t size
    );

    ~MemoryBlock();

    MemoryBlock(const MemoryBlock&) = delete;
    MemoryBlock& operator=(const MemoryBlock&) = delete;

    MemoryBlock(MemoryBlock&& other) noexcept;
    MemoryBlock& operator=(MemoryBlock&& other) noexcept;

    void* data() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return size_; }
    bool valid() const noexcept { return ptr_ != nullptr; }
    explicit operator bool() const noexcept { return valid(); }

    void reset() noexcept;

private:
    MemoryPool* pool_ = nullptr;
    void* ptr_ = nullptr;
    std::size_t size_ = 0;
};

class MemoryPool {
public:
    MemoryPool(
        std::size_t block_size,
        std::size_t num_blocks,
        std::size_t alignment = 64
    );

    ~MemoryPool();

    MemoryPool(const MemoryPool&) = delete;
    MemoryPool& operator=(const MemoryPool&) = delete;
    MemoryPool(MemoryPool&&) = delete;
    MemoryPool& operator=(MemoryPool&&) = delete;

    void* allocate();
    void deallocate(void* ptr);

    MemoryBlock allocate_block();

    std::size_t block_size() const noexcept { return aligned_block_size_; }
    std::size_t num_blocks() const noexcept { return num_blocks_; }
    std::size_t free_blocks() const noexcept { return free_list_.size(); }
    std::size_t used_blocks() const noexcept { return num_blocks_ - free_list_.size(); }
    std::size_t total_bytes() const noexcept { return total_bytes_; }
    std::size_t alignment() const noexcept { return alignment_; }

private:
    std::size_t aligned_block_size_ = 0;
    std::size_t num_blocks_ = 0;
    std::size_t alignment_ = 64;
    std::size_t total_bytes_ = 0;

    std::uint8_t* base_ = nullptr;
    std::vector<std::size_t> free_list_;
    std::vector<std::uint8_t> allocated_;
};

} // namespace minillm