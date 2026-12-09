
#pragma once

#include <torch/torch.h>
#include <cstdint>

#include "minillm/linear.h"

namespace minillm {

struct FFNParams {
    torch::Tensor w1;
    torch::Tensor b1;
    torch::Tensor w2;
    torch::Tensor b2;
};

class FeedForward {
public:
    explicit FeedForward(
        const FFNParams& params
    );

    torch::Tensor forward(
        const torch::Tensor& input
    ) const;

private:
    Linear fc1_;
    Linear fc2_;

    std::int64_t hidden_size_;
    std::int64_t intermediate_size_;
};

} // namespace minillm
