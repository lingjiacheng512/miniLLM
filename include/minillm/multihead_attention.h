
#pragma once

#include <torch/torch.h>
#include <cstdint>
#include "minillm/linear.h"
#include "minillm/kv_cache.h"
#include "minillm/paged_attention.h"

namespace minillm {

// 保存 Attention 的构造参数
struct AttentionParams {
    torch::Tensor wq, wk, wv, wo;
    torch::Tensor bq, bk, bv, bo;
};

class MultiHeadAttention {
public:
    MultiHeadAttention(
        const AttentionParams& params,
        std::int64_t num_heads
    );

    torch::Tensor forward(
        const torch::Tensor& input,
        std::int64_t position_offset = 0
    ) const;
    torch::Tensor forward_cached(
        const torch::Tensor& input,
        LayerKVCache& cache
    ) const;
    torch::Tensor forward_paged(
        const torch::Tensor& input,
        PagedKVCache& paged_cache,
        std::int64_t layer_idx,
        const BlockTable& block_table,
        std::int64_t start_pos
    ) const;

private:
    Linear q_proj_;
    Linear k_proj_;
    Linear v_proj_;
    Linear out_proj_;

    std::int64_t num_heads_;
    std::int64_t hidden_size_;
};

} // namespace minillm
