#include "minillm/block_allocator.h"

#include <stdexcept>

namespace minillm {

BlockHandle::BlockHandle(
    BlockAllocator* allocator,
    std::int64_t block_id
)
    : allocator_(allocator),
      block_id_(block_id) {}

BlockHandle::~BlockHandle() {
    reset();
}

BlockHandle::BlockHandle(const BlockHandle& other)
    : allocator_(other.allocator_),
      block_id_(other.block_id_) {
    // TODO 1: 拷贝构造并递增对应块引用计数
    if(valid()){
        allocator_->retain(block_id_);
    }
}

BlockHandle& BlockHandle::operator=(const BlockHandle& other) {
    // TODO 2: 实现拷贝赋值并保持引用计数正确
    if(this != &other){
        if(other.valid()){
            other.allocator_->retain(other.block_id_);

        }
        reset();
        allocator_ = other.allocator_;
        block_id_ = other.block_id_;
    }
    return *this;
}

BlockHandle::BlockHandle(BlockHandle&& other) noexcept
    : allocator_(other.allocator_),
      block_id_(other.block_id_) {
    // TODO 3: 清空源句柄持有的块状态
    other.allocator_ = nullptr;
    other.block_id_ = -1;
}

BlockHandle& BlockHandle::operator=(BlockHandle&& other) noexcept {
    // TODO 4: 实现移动赋值
    if(this != &other){   
        reset();
        allocator_ = other.allocator_;
        block_id_ = other.block_id_;
        other.allocator_ = nullptr;
        other.block_id_ = -1;
    }
    return *this;
}

void BlockHandle::reset() noexcept {
    // TODO 5: 释放当前引用并重置为空句柄
    if(valid()){
        allocator_->release(block_id_);
        allocator_ = nullptr;
        block_id_ = -1;
    }
}

BlockAllocator::BlockAllocator(std::size_t num_blocks)
    : num_blocks_(num_blocks) {
    // TODO 6: 校验块数量并初始化空闲栈与计数表
    if(num_blocks <=0 ){
        throw std::invalid_argument("invalid num_block");
    }
    free_blocks_.reserve(num_blocks_);
    for(size_t i = 0;i<num_blocks_;i++){
        free_blocks_.push_back(num_blocks_ - i - 1);
    }
    ref_counts_.assign(num_blocks_,0);
}

std::optional<std::int64_t> BlockAllocator::allocate() {
    // TODO 7: 弹出栈顶空闲块并标记为已分配
    if(!free_blocks_.empty()){
        auto idx = free_blocks_.back();
        free_blocks_.pop_back();
        ref_counts_[idx]++;
        return idx;
    }
    return std::nullopt;
}

std::optional<std::vector<std::int64_t>> BlockAllocator::allocate_batch(
    std::size_t count
) {
    // TODO 8: 原子性地批量分配指定数量物理块
    std::vector<std::int64_t> idxs;
    bool flag = true;
    for(size_t i = 0 ;i< count;i++){
        auto idx = allocate();
        if(!idx.has_value()){
            flag = false;
        }else{
            idxs.push_back(idx.value());
        }
    }
    if(flag){
        return idxs;
    }else{
        while(idxs.size() > 0){
            auto idx = idxs.back();
            idxs.pop_back();
            release(idx);
        }
    }
    return std::nullopt;
}

BlockHandle BlockAllocator::allocate_handle() {
    auto id = allocate();
    if (!id.has_value()) {
        return BlockHandle{};
    }
    return BlockHandle{this, *id};
}

void BlockAllocator::retain(std::int64_t block_id) {
    // TODO 9: 校验块状态并递增引用计数
    validate_block_id(block_id);
    if(ref_counts_[block_id] == 0){
        throw std::logic_error("logic error");
    }
    ref_counts_[block_id]++;
}

void BlockAllocator::release(std::int64_t block_id) {
    // TODO 10: 递减引用计数并在归零时回收块
    validate_block_id(block_id);
    if(ref_counts_[block_id] == 0){
        throw std::logic_error("logic error");
    }
    ref_counts_[block_id]--;
    if(ref_counts_[block_id] == 0){
        free_blocks_.push_back(block_id);
    }
}

std::size_t BlockAllocator::ref_count(std::int64_t block_id) const {
    // TODO 11: 查询指定块的当前引用计数
    validate_block_id(block_id);
    return ref_counts_[block_id];
}

bool BlockAllocator::is_allocated(std::int64_t block_id) const {
    // TODO 12: 判断指定块当前是否处于已分配状态
    validate_block_id(block_id);
    if(ref_counts_[block_id] > 0){
        return true;
    }
    return false;
}

bool BlockAllocator::is_shared(std::int64_t block_id) const {
    // TODO 13: 判断指定块当前是否被多方共享
    validate_block_id(block_id);
    if(ref_counts_[block_id] > 1){
        return true;
    }
    return false;
}

void BlockAllocator::validate_block_id(std::int64_t block_id) const {
    // TODO 14: 校验物理块编号是否越界
    if(block_id< 0 || block_id >= num_blocks_){
        throw std::out_of_range("out of range");
    }
}

} // namespace minillm