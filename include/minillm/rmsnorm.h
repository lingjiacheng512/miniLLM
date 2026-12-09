
#pragma once

#include <torch/torch.h>

namespace minillm {

class RMSNorm {
public:
    RMSNorm(
        const torch::Tensor& weight,
        double eps = 1e-5
    );

    torch::Tensor forward(
        const torch::Tensor& input
    ) const;

private:
    torch::Tensor weight_;
    double eps_;
};

} // namespace minillm
