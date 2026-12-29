
#pragma once

#include <torch/torch.h>
#include <optional>
#include <cstdint>

#include "minillm/causal_lm.h"
#include "minillm/sampler.h"

namespace minillm {

struct GenerationConfig {
    std::int64_t max_new_tokens = 32;
    std::optional<std::int64_t> eos_token_id;
    SamplingConfig sampling;
    bool preallocate_kv_cache = false;
    std::int64_t paged_block_size = 16;
};

struct GenerationStats {
    std::int64_t prompt_tokens = 0;

    std::int64_t generated_tokens = 0;

    double total_ms = 0.0;

    std::optional<double> ttft_ms;

    std::optional<double> tpot_ms;

    double tokens_per_second = 0.0;
};

class Generator {
public:
    explicit Generator(const CausalLM& model)
        : model_(model)
    {
    }

    torch::Tensor generate(
        const torch::Tensor& prompt_ids,
        const GenerationConfig& config,
        GenerationStats* stats = nullptr
    ) const;

    torch::Tensor generate_cached(
        const torch::Tensor& prompt_ids,
        const GenerationConfig& config,
        GenerationStats* stats = nullptr
    ) const;
    torch::Tensor generate_paged(
        const torch::Tensor& prompt_ids,
        const GenerationConfig& config,
        GenerationStats* stats = nullptr
    ) const;
    std::vector<torch::Tensor> generate_branched_paged(
        const torch::Tensor& prompt_ids,
        const GenerationConfig& config,
        std::int64_t num_branches,
        PagedKVCache& kv_cache,
        BlockAllocator& allocator
    ) const;

private:
    const CausalLM& model_;
};

} // namespace minillm
