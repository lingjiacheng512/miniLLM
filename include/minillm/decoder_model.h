
#pragma once

#include <torch/torch.h>
#include <cstdint>
#include <vector>

#include "minillm/token_embedding.h"
#include "minillm/transformer_block.h"
#include "minillm/paged_attention.h"

namespace minillm {

struct ModelConfig {
    std::int64_t vocab_size;
    std::int64_t hidden_size;
    std::int64_t num_heads;
    std::int64_t num_layers;
    std::int64_t intermediate_size;

    double rms_norm_eps = 1e-5;
};

struct ModelParams {
    torch::Tensor embedding_weight;

    std::vector<TransformerBlockParams> layers;
};

class DecoderModel {
public:
    DecoderModel(
        const ModelConfig& config,
        const ModelParams& params
    );

    torch::Tensor forward(
        const torch::Tensor& token_ids,
        std::int64_t position_offset = 0
    ) const;
    
    torch::Tensor forward_cached(
        const torch::Tensor& token_ids,
        KVCache& cache
    ) const;
    torch::Tensor forward_paged(
        const torch::Tensor& token_ids,
        PagedKVCache& paged_cache,
        BlockTable& block_table
    ) const;

private:
    ModelConfig config_;

    TokenEmbedding embedding_;

    std::vector<TransformerBlock> blocks_;
};

} // namespace minillm
