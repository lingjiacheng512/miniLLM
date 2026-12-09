
#pragma once

#include <torch/torch.h>
#include <cstdint>

namespace minillm {

class TokenEmbedding {
public:
    explicit TokenEmbedding(
        const torch::Tensor& weight
    );

    torch::Tensor forward(
        const torch::Tensor& token_ids
    ) const;

private:
    torch::Tensor weight_;

    std::int64_t vocab_size_ = 0;
    std::int64_t hidden_size_ = 0;
};

} // namespace minillm
