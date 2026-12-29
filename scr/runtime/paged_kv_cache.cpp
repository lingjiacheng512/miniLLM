#include "minillm/paged_kv_cache.h"

#include <algorithm>
#include <limits>

namespace minillm {

PagedKVCache::PagedKVCache(const PagedKVCacheConfig& config)
    : config_(config) {
    // TODO 1: 校验分页缓存配置并分配全局键值存储
    TORCH_CHECK(config.num_layers > 0 &&
                config.num_blocks > 0 &&
                config.num_heads > 0 &&
                config.head_dim > 0 &&
                config.block_size > 0,
                "config is illegal");
    key_cache_ = torch::empty({config_.num_layers,config_.num_blocks,config_.num_heads,config_.block_size,config_.head_dim},torch::TensorOptions().dtype(torch::kFloat32));
    value_cache_ = torch::empty_like(key_cache_);
}

void PagedKVCache::write_kv(
    std::int64_t layer_idx,
    const BlockTable& block_table,
    std::int64_t start_pos,
    const torch::Tensor& key,
    const torch::Tensor& value
) {
    // TODO 2: 校验层号页表与张量并按块写入键值
    TORCH_CHECK(layer_idx >= 0 && layer_idx < config_.num_layers,
                "layer_idx is illegal");
    TORCH_CHECK(block_table.block_size() == config_.block_size,"block_size is illegal");
    TORCH_CHECK(key.defined() && value.defined(), "key/value undefined");
    TORCH_CHECK(key.dim() == 4 && value.dim() == 4, "must be [B ,H, T, d]");
    TORCH_CHECK(key.sizes().equals(value.sizes()), "key/value shape mismatch");
    TORCH_CHECK(key.size(0) == 1 && value.size(0) == 1,"key/value batch must be 1");
    const auto T = key.size(2);
    TORCH_CHECK(T > 0, "no tokens to write");
    TORCH_CHECK(key.size(1) == config_.num_heads &&
                key.size(3) == config_.head_dim, "head/dim mismatch");
    TORCH_CHECK(key.is_cpu() && key.scalar_type() == torch::kFloat32, "must be CPU f32");
    TORCH_CHECK(value.is_cpu() && value.scalar_type() == torch::kFloat32, "must be CPU f32");
    TORCH_CHECK(torch::isfinite(key).all().item<bool>() &&
                torch::isfinite(value).all().item<bool>(),
                "key/value contain NaN or Inf");
    TORCH_CHECK(start_pos >= 0 && T <= block_table.num_tokens() - start_pos,
            "token range overflow");
    auto key_3d = key.squeeze(0);
    auto value_3d = value.squeeze(0);
    std::int64_t written = 0;
    while (written < T) {
        const BlockLocation loc = block_table.locate(start_pos + written);
        const std::int64_t chunk = std::min(
            config_.block_size - loc.block_offset,
            T - written
        );

        key_block(layer_idx, loc.physical_block)
            .narrow(1, loc.block_offset, chunk)
            .copy_(key_3d.narrow(1, written, chunk));

        value_block(layer_idx, loc.physical_block)
            .narrow(1, loc.block_offset, chunk)
            .copy_(value_3d.narrow(1, written, chunk));

        written += chunk;
    }
}

torch::Tensor PagedKVCache::key_block(
    std::int64_t layer_idx,
    std::int64_t physical_block_id
) const {
    // TODO 3: 校验索引并返回指定物理块的键视图
    validate_layer_and_block(layer_idx, physical_block_id);
    return  key_cache_.select(0,layer_idx).select(0,physical_block_id);
}

torch::Tensor PagedKVCache::value_block(
    std::int64_t layer_idx,
    std::int64_t physical_block_id
) const {
    validate_layer_and_block(layer_idx, physical_block_id);
    return  value_cache_.select(0,layer_idx).select(0,physical_block_id);
}

torch::Tensor PagedKVCache::gather_key(
    std::int64_t layer_idx,
    const BlockTable& block_table
) const {
    // TODO 5: 按页表顺序汇聚当前序列的完整键张量
    TORCH_CHECK(layer_idx >= 0 && layer_idx < config_.num_layers,
                "layer_idx is illegal");
    TORCH_CHECK(!block_table.empty(), "block_table empty");
    TORCH_CHECK(block_table.block_size() == config_.block_size,"block_size is illegal");
    std::vector<torch::Tensor> parts;
    parts.reserve(block_table.num_blocks());
    const auto num_tokens = block_table.num_tokens();
    auto phys = block_table.physical_block_ids();
    for(std::int64_t i = 0;i<phys.size();i++){
        auto blk = key_block(layer_idx,phys[i]);
        const std::int64_t n = std::min(config_.block_size,num_tokens - i * config_.block_size);
        parts.push_back(blk.narrow(1,0,n));
    }
    return torch::cat(parts,1).unsqueeze(0);
}

torch::Tensor PagedKVCache::gather_value(
    std::int64_t layer_idx,
    const BlockTable& block_table
) const {
    // TODO 6: 按页表顺序汇聚当前序列的完整值张量
    TORCH_CHECK(layer_idx >= 0 && layer_idx < config_.num_layers,
                "layer_idx is illegal");
    TORCH_CHECK(!block_table.empty(), "block_table empty");
    TORCH_CHECK(block_table.block_size() == config_.block_size,"block_size is illegal");
    std::vector<torch::Tensor> parts;
    parts.reserve(block_table.num_blocks());
    const auto num_tokens = block_table.num_tokens();
    auto phys = block_table.physical_block_ids();
    for(std::int64_t i = 0;i<phys.size();i++){
        auto blk = value_block(layer_idx,phys[i]);
        const std::int64_t n = std::min(config_.block_size,num_tokens - i * config_.block_size);
        parts.push_back(blk.narrow(1,0,n));
    }
    return torch::cat(parts,1).unsqueeze(0);
}

void PagedKVCache::copy_block(
    std::int64_t src_block_id,
    std::int64_t dst_block_id
) {
    // TODO 7: 校验编号并跨全部层复制物理块键值
    TORCH_CHECK(src_block_id >= 0 && src_block_id < config_.num_blocks,
                "src_block_id out of range");
    TORCH_CHECK(dst_block_id >= 0 && dst_block_id < config_.num_blocks,
                "dst_block_id out of range");
    if (src_block_id == dst_block_id) {
        return;
    }
    key_cache_.select(1, dst_block_id)
        .copy_(key_cache_.select(1, src_block_id));
    value_cache_.select(1, dst_block_id)
        .copy_(value_cache_.select(1, src_block_id));
}

std::int64_t PagedKVCache::memory_bytes() const noexcept {
    // TODO 8: 计算全局键值缓存占用的总字节数
    return key_cache_.nbytes() + value_cache_.nbytes();
}

void PagedKVCache::validate_layer_and_block(
    std::int64_t layer_idx,
    std::int64_t physical_block_id
) const {
    // TODO 9: 校验层索引与物理块编号是否合法
    TORCH_CHECK(layer_idx >= 0 && layer_idx < config_.num_layers,
                "layer_idx is illegal");
    TORCH_CHECK(physical_block_id >= 0 && physical_block_id < config_.num_blocks,
                "physical_block_id is illegal");
}

void PagedKVCache::prepare_write(
    BlockTable& block_table,
    std::int64_t start_pos,
    std::int64_t num_new_tokens
) {
    torch::NoGradGuard no_grad;

    // TODO 1: 校验写入范围并筛选需要写时复制的逻辑块

    // TODO 2: 为共享物理块分配新块并跨层拷贝历史键值

    // TODO 3: 用新物理块替换页表映射并释放旧块引用
}

} // namespace minillm