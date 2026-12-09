
#pragma once

#include <torch/torch.h>
#include <cstdint>

#include "minillm/decoder_model.h"
#include "minillm/rmsnorm.h"
#include "minillm/linear.h"

namespace minillm {

struct CausalLMParams {
    ModelParams decoder;

    torch::Tensor final_norm_weight;
    torch::Tensor lm_head_weight;
};

class CausalLM {
public:
    CausalLM(
        const ModelConfig& config,
        const CausalLMParams& params
    );

    torch::Tensor forward(
        const torch::Tensor& token_ids,
        std::int64_t position_offset = 0
    ) const;

    torch::Tensor forward_last(
        const torch::Tensor& token_ids,
        std::int64_t position_offset = 0
    ) const;

    std::int64_t vocab_size() const noexcept{
        return config_.vocab_size;
    }

    torch::Tensor forward_cached(
        const torch::Tensor& token_ids,
        KVCache& cache
    ) const;

    torch::Tensor forward_last_cached(
        const torch::Tensor& token_ids,
        KVCache& cache
    ) const;

    std::int64_t num_layers() const noexcept {
        return config_.num_layers;
    }

private:
    ModelConfig config_;

    DecoderModel decoder_;
    RMSNorm final_norm_;
    Linear lm_head_;
};

} // namespace minillm
