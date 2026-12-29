#pragma once

#include <cstdint>
#include <torch/torch.h>

#include "minillm/block_table.h"

namespace minillm {

struct PagedKVCacheConfig {
    std::int64_t num_layers = 0;
    std::int64_t num_blocks = 0;
    std::int64_t num_heads = 0;
    std::int64_t block_size = 0;
    std::int64_t head_dim = 0;
};

class PagedKVCache {
public:
    explicit PagedKVCache(const PagedKVCacheConfig& config);

    PagedKVCache(const PagedKVCache&) = delete;
    PagedKVCache& operator=(const PagedKVCache&) = delete;
    PagedKVCache(PagedKVCache&&) = delete;
    PagedKVCache& operator=(PagedKVCache&&) = delete;

    void write_kv(
        std::int64_t layer_idx,
        const BlockTable& block_table,
        std::int64_t start_pos,
        const torch::Tensor& key,
        const torch::Tensor& value
    );

    torch::Tensor key_block(
        std::int64_t layer_idx,
        std::int64_t physical_block_id
    ) const;

    torch::Tensor value_block(
        std::int64_t layer_idx,
        std::int64_t physical_block_id
    ) const;

    torch::Tensor gather_key(
        std::int64_t layer_idx,
        const BlockTable& block_table
    ) const;

    torch::Tensor gather_value(
        std::int64_t layer_idx,
        const BlockTable& block_table
    ) const;

    void copy_block(
        std::int64_t src_block_id,
        std::int64_t dst_block_id
    );

    void prepare_write(
        BlockTable& block_table,
        std::int64_t start_pos,
        std::int64_t num_new_tokens
    );

    const PagedKVCacheConfig& config() const noexcept { return config_; }
    const torch::Tensor& key_cache() const noexcept { return key_cache_; }
    const torch::Tensor& value_cache() const noexcept { return value_cache_; }
    std::int64_t memory_bytes() const noexcept;

private:
    void validate_layer_and_block(
        std::int64_t layer_idx,
        std::int64_t physical_block_id
    ) const;

    PagedKVCacheConfig config_;
    torch::Tensor key_cache_;
    torch::Tensor value_cache_;
};

} // namespace minillm