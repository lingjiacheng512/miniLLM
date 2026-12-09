
#pragma once

#include <torch/torch.h>
#include <cstdint>

namespace minillm {

torch::Tensor apply_rope(
    const torch::Tensor& x,
    std::int64_t position_offset = 0
);

} // namespace minillm
