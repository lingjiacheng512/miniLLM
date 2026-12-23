#pragma once

#include <cstdint>
#include <torch/torch.h>

#include "minillm/block_table.h"
#include "minillm/paged_kv_cache.h"

namespace minillm {

torch::Tensor make_block_causal_mask(
    std::int64_t query_start_pos,
    std::int64_t query_len,
    std::int64_t block_start_pos,
    std::int64_t block_valid_len
);

torch::Tensor paged_attention(
    const torch::Tensor& query,
    const PagedKVCache& kv_cache,
    std::int64_t layer_idx,
    const BlockTable& block_table
);

torch::Tensor paged_attention_fused(
    const torch::Tensor& query,
    const PagedKVCache& kv_cache,
    std::int64_t layer_idx,
    const BlockTable& block_table
);

} // namespace minillm