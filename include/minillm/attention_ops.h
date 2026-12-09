#pragma once

#include <torch/torch.h>

namespace minillm {

torch::Tensor split_heads(
    const torch::Tensor& x,
    int64_t num_heads
);

torch::Tensor causal_attention(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v
);

torch::Tensor merge_heads(
    const torch::Tensor& x
);
torch::Tensor make_causal_mask(
    std::int64_t query_len,
    std::int64_t key_len
);
torch::Tensor causal_attention_with_past(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v
);

}