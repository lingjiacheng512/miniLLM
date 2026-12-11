#include "minillm/memory_pool.h"

#include <limits>
#include <new>
#include <stdexcept>

namespace {

bool is_power_of_two(std::size_t x) {
    return x > 0 && (x & (x - 1)) == 0;
}

std::size_t align_up(
    std::size_t size,
    std::size_t alignment
) {
    // TODO 1: 检查对齐溢出并计算向上对齐字节数
    if (!is_power_of_two(alignment)) throw std::invalid_argument("alignment not power of two");
    const std::size_t mask = alignment - 1;
    if(size > static_cast<std::size_t>(-1) - mask){
        throw std::overflow_error("size + mask overflow");
    }

    return (size + mask) & ~mask;
}

} // namespace

namespace minillm {

MemoryBlock::MemoryBlock(
    MemoryPool* pool,
    void* ptr,
    std::size_t size
)
    : pool_(pool),
      ptr_(ptr),
      size_(size) {}

MemoryBlock::~MemoryBlock() {
    reset();
}

MemoryBlock::MemoryBlock(MemoryBlock&& other) noexcept
    : pool_(other.pool_),
      ptr_(other.ptr_),
      size_(other.size_) {
    // TODO 2: 清空被移动对象的所有权状态
    other.pool_ = nullptr;
    other.ptr_ = nullptr;
    other.size_ = 0;

}

MemoryBlock& MemoryBlock::operator=(MemoryBlock&& other) noexcept {
    // TODO 3: 实现移动赋值
    if(this != &other){
        reset();
        pool_ = other.pool_;
        ptr_ = other.ptr_;
        size_ = other.size_;
        other.pool_ = nullptr;
        other.ptr_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

void MemoryBlock::reset() noexcept {
    // TODO 4: 归还持有的内存块并重置为空状态
    if(ptr_ != nullptr && pool_ != nullptr){
        pool_ -> deallocate(ptr_);
    }
    ptr_ = nullptr;
    pool_ = nullptr;
    size_ = 0;
    return ;
}

MemoryPool::MemoryPool(
    std::size_t block_size,
    std::size_t num_blocks,
    std::size_t alignment
)
    : num_blocks_(num_blocks),
      alignment_(alignment) {
    // TODO 5: 校验块大小、数量与对齐参数合法性
    if( block_size <= 0 || num_blocks_ <= 0 || !is_power_of_two(alignment)){
        throw std::invalid_argument("invalid_argument");
    }
    // TODO 6: 检查乘法溢出并计算总字节数
    aligned_block_size_ = align_up(block_size,alignment);
    if(aligned_block_size_ > static_cast<size_t>(-1) / num_blocks_){
        throw std::overflow_error("overflow_error");
    }
    total_bytes_ = aligned_block_size_ * num_blocks_;
    // TODO 7: 初始化状态表并分配对齐物理内存
    free_list_.reserve(num_blocks_);
    for(std::size_t i = 0;i<num_blocks_;i++){
        free_list_.push_back(num_blocks_-i-1);
    }
    allocated_.assign(num_blocks_,0);
    base_ = static_cast<std::uint8_t*>(
        ::operator new(total_bytes_,std::align_val_t{alignment_})
    );

}

MemoryPool::~MemoryPool() {
    // TODO 8: 释放池内对齐内存并置空指针
    if(base_ != nullptr){
        ::operator delete(base_,std::align_val_t{alignment_});
    }
    base_ = nullptr;
}

void* MemoryPool::allocate() {
    // TODO 9: 从空闲表分配一个可用内存块
    if(free_list_.size() != 0){
        auto allocate_num = free_list_.back();
        free_list_.pop_back();
        auto allocate_ptr = base_ + allocate_num * aligned_block_size_;
        allocated_[allocate_num] = 1;
        return allocate_ptr;
    }
    return nullptr;
}

void MemoryPool::deallocate(void* ptr) {
    // TODO 10: 校验指针合法性并归还空闲表
    if(ptr == nullptr)  return ;
    auto p = reinterpret_cast<std::uintptr_t>(ptr);
    const auto base_addr = reinterpret_cast<std::uintptr_t>(base_);
    if(p < base_addr || p >= base_addr + total_bytes_)  throw std::invalid_argument("invalid_argument");
    std::uintptr_t offset = p - base_addr;
    if(offset % aligned_block_size_ != 0)    throw std::invalid_argument("invalid_argument");
    std::size_t idx = offset / aligned_block_size_;
    if(allocated_[idx] == 0)    throw std::logic_error("logic_error");
    free_list_.push_back(idx);
    allocated_[idx] = 0;
    return ;
}

MemoryBlock MemoryPool::allocate_block() {
    void* ptr = allocate();
    if (ptr == nullptr) {
        return MemoryBlock{};
    }
    return MemoryBlock{this, ptr, aligned_block_size_};
}

} // namespace minillm