#include "minillm/block_table.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace minillm {

BlockTable::BlockTable(
    BlockAllocator* allocator,
    std::int64_t block_size
)
    : allocator_(allocator),
      block_size_(block_size) {
    // TODO 1: 校验分配器指针与块容量参数
    if(allocator_ == nullptr || block_size_ <= 0){
        throw std::invalid_argument("invalid_argument");
    }
}

BlockTable::BlockTable(BlockTable&& other) noexcept
    : allocator_(other.allocator_),
      block_size_(other.block_size_),
      num_tokens_(other.num_tokens_),
      blocks_(std::move(other.blocks_)) {
    // TODO 2: 清空源页表的令牌计数状态
    other.num_tokens_ = 0;
}

BlockTable& BlockTable::operator=(BlockTable&& other) noexcept {
    // TODO 3: 实现移动赋值并清空源状态
    if (this == &other) {
        return *this;
    }
    allocator_ = other.allocator_;
    block_size_ = other.block_size_;
    num_tokens_ = other.num_tokens_;
    blocks_ = std::move(other.blocks_);
    other.num_tokens_ = 0;
    return *this;
}

bool BlockTable::append_tokens(std::int64_t num_new_tokens) {
    // TODO 4: 校验新增数量并按需原子扩容物理块
    if(num_new_tokens < 0){
        throw std::invalid_argument("invalid_argument");
    }
    
    if(num_tokens_ +num_new_tokens <= block_size_* blocks_.size()){ 
        num_tokens_ += num_new_tokens;
        return true;
    }else{
        std::size_t new_blocks_size = (num_tokens_ + num_new_tokens - 1)/block_size_ + 1 - static_cast<std::int64_t>(blocks_.size());
        std::optional<std::vector<std::int64_t>> new_blocks = allocator_->allocate_batch(new_blocks_size);
        if(new_blocks.has_value()){
            for(auto i : new_blocks.value()){
                blocks_.push_back(minillm::BlockHandle(allocator_,i));
            }
            num_tokens_ += num_new_tokens;
            return true;
        }
    }
    return false;
}

BlockLocation BlockTable::locate(std::int64_t token_pos) const {
    // TODO 5: 计算指定令牌对应的逻辑块与物理槽位
    if(token_pos < 0 || token_pos >= num_tokens_){
        throw std::out_of_range("out_of_range");
    }
    BlockLocation ans;
    ans.logical_block = token_pos / block_size_;
    ans.physical_block = blocks_[ans.logical_block].block_id();
    ans.block_offset = token_pos % block_size_;
    return ans;
}

std::int64_t BlockTable::physical_block_id(
    std::int64_t logical_block_id
) const {
    // TODO 6: 校验逻辑块号并返回对应物理块编号
    if(logical_block_id < 0 || logical_block_id >= blocks_.size()){
        throw std::out_of_range("logical_block_id is illegal");
    }
    return blocks_[logical_block_id].block_id();
}

std::int64_t BlockTable::slot_id(std::int64_t token_pos) const {
    // TODO 7: 计算指定令牌对应的全局物理槽位号
    if(token_pos < 0 || token_pos >= num_tokens_){
        throw std::out_of_range("out_of_range");
    }
    return physical_block_id(token_pos / block_size_) * block_size_ + token_pos % block_size_;
}

std::vector<std::int64_t> BlockTable::physical_block_ids() const {
    // TODO 8: 导出当前页表的全部物理块编号列表
    std::vector<std::int64_t> block_ids;
    block_ids.reserve(blocks_.size());
    for(const auto& block : blocks_){
        block_ids.push_back(block.block_id());
    }
    return block_ids;
}

BlockTable BlockTable::fork() const {
    // TODO 9: 构造共享全部物理块的分叉页表
    BlockTable new_table(allocator_,block_size_);
    for(const auto& block : blocks_){
        new_table.blocks_.push_back(block);
    }
    new_table.num_tokens_ = num_tokens_;
    return new_table;
}

void BlockTable::replace_block(
    std::int64_t logical_block_id,
    BlockHandle new_block
) {
    // TODO 10: 校验参数并替换指定逻辑块句柄
    if(logical_block_id < 0 || logical_block_id >= blocks_.size()){
        throw std::out_of_range("logical_block_id is illegal");
    }
    if(!new_block.valid()){
        throw std::invalid_argument("new_block is invalid");
    }
    blocks_[logical_block_id] = std::move(new_block);
}

void BlockTable::clear() noexcept {
    // TODO 11: 释放全部块句柄并重置令牌计数
    blocks_.clear();
    num_tokens_ = 0;
}

} // namespace minillm