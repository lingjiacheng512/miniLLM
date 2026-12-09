
#pragma once

#include <torch/torch.h>
#include <cstdint>

namespace minillm {

enum class SamplingMode {
    Greedy,
    Multinomial
};

struct SamplingConfig {
    SamplingMode mode = SamplingMode::Greedy;

    double temperature = 1.0;

    // 0 表示不进行 Top-K 过滤
    std::int64_t top_k = 0;
};

torch::Tensor sample_next_token(
    const torch::Tensor& logits,
    const SamplingConfig& config
);

} // namespace minillm
