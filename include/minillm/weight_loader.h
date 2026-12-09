
#pragma once

#include <torch/torch.h>
#include <filesystem>
#include <unordered_map>
#include <vector>
#include <string>
#include <cstdint>
#include <algorithm>
#include <numeric>

#include "minillm/causal_lm.h"

namespace minillm {

using TensorMap =
    std::unordered_map<std::string, torch::Tensor>;

struct LoadedWeights {
    ModelConfig config;

    TensorMap tensors;
};

torch::Tensor load_f32_tensor(
    const std::filesystem::path& path,
    const std::vector<std::int64_t>& shape
);

LoadedWeights load_weights(
    const std::filesystem::path& directory
);

CausalLMParams build_model_params(
    const LoadedWeights& loaded
);

} // namespace minillm
