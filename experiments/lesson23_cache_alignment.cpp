#include <torch/torch.h>
#include <iostream>
#include <vector>

#include "minillm/causal_lm.h"
#include "minillm/generator.h"

static minillm::TransformerBlockParams make_random_block(
    std::int64_t D,
    std::int64_t D_ff
) {
    minillm::TransformerBlockParams p;

    p.norm1_weight = torch::randn({D});
    p.norm2_weight = torch::randn({D});

    p.attention.wq = torch::randn({D, D});
    p.attention.wk = torch::randn({D, D});
    p.attention.wv = torch::randn({D, D});
    p.attention.wo = torch::randn({D, D});

    p.attention.bq = torch::randn({D});
    p.attention.bk = torch::randn({D});
    p.attention.bv = torch::randn({D});
    p.attention.bo = torch::randn({D});

    p.ffn.w1 = torch::randn({D_ff, D});
    p.ffn.w2 = torch::randn({D, D_ff});
    p.ffn.b1 = torch::randn({D_ff});
    p.ffn.b2 = torch::randn({D});

    return p;
}

int main() {
    torch::manual_seed(42);

    minillm::ModelConfig cfg;
    cfg.vocab_size = 16;
    cfg.hidden_size = 8;
    cfg.num_heads = 2;
    cfg.num_layers = 2;
    cfg.intermediate_size = 16;
    cfg.rms_norm_eps = 1e-5;

    minillm::CausalLMParams params;
    params.decoder.embedding_weight =
        torch::randn({cfg.vocab_size, cfg.hidden_size});
    for (std::int64_t i = 0; i < cfg.num_layers; ++i) {
        params.decoder.layers.push_back(
            make_random_block(cfg.hidden_size, cfg.intermediate_size)
        );
    }
    params.final_norm_weight = torch::randn({cfg.hidden_size});
    params.lm_head_weight =
        torch::randn({cfg.vocab_size, cfg.hidden_size});

    minillm::CausalLM model(cfg, params);

    torch::NoGradGuard no_grad;

    auto ids = torch::tensor(
        {{1, 3, 5, 7, 9}},
        torch::kInt64
    );

    auto expected = model.forward(ids);

    minillm::KVCache cache(model.num_layers());

    std::vector<torch::Tensor> outputs;

    for (std::int64_t i = 0; i < ids.size(1); ++i) {
        auto input = ids.narrow(1, i, 1);

        auto output = model.forward_cached(input, cache);

        outputs.push_back(output);

        TORCH_CHECK(cache.seq_len() == i + 1);
    }

    auto actual = torch::cat(outputs, 1);

    TORCH_CHECK(actual.sizes().equals(expected.sizes()));

    auto max_error =
        (actual - expected).abs().max().item<float>();

    std::cout << "Max error: " << max_error << "\n";

    TORCH_CHECK(max_error < 1e-5,
                "KV Cache alignment failed");

    minillm::Generator generator(model);

    minillm::GenerationConfig config;
    config.max_new_tokens = 10;
    config.sampling.mode =
        minillm::SamplingMode::Greedy;

    auto naive = generator.generate(ids, config);

    auto cached = generator.generate_cached(ids, config);

    TORCH_CHECK(torch::equal(naive, cached),
                "Generation mismatch");

    std::cout << "Generation alignment passed\n";

    std::cout << "All lesson23 tests passed\n";
    return 0;
}