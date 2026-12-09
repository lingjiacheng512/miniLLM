
#pragma once

#include <torch/torch.h>
#include <cstdint>

#include "minillm/rmsnorm.h"
#include "minillm/multihead_attention.h"
#include "minillm/feed_forward.h"

namespace minillm {

struct TransformerBlockParams {
    torch::Tensor norm1_weight;
    torch::Tensor norm2_weight;

    AttentionParams attention;
    FFNParams ffn;
};

class TransformerBlock {
public:
    TransformerBlock(
        const TransformerBlockParams& params,
        std::int64_t num_heads,
        double eps = 1e-5
    );

    torch::Tensor forward(
        const torch::Tensor& input,
        std::int64_t position_offset = 0
    ) const;

    torch::Tensor forward_cached(
        const torch::Tensor& input,
        LayerKVCache& cache
    ) const;

private:
    RMSNorm norm1_;
    MultiHeadAttention attention_;

    RMSNorm norm2_;
    FeedForward ffn_;

    std::int64_t hidden_size_;
};

} // namespace minillm
