#pragma once

#include <torch/torch.h>

namespace minillm {

torch::Tensor residual_add(
    const torch::Tensor& input,
    const torch::Tensor& branch_output
);

} // namespace minillm