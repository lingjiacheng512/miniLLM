
#include <torch/torch.h>
#include <iostream>

#include "minillm/generator.h"

minillm::TransformerBlockParams make_zero_block() {
    minillm::TransformerBlockParams p;

    p.norm1_weight = torch::ones({4});
    p.norm2_weight = torch::ones({4});

    // Attention
    p.attention.wq = torch::zeros({4, 4});
    p.attention.wk = torch::zeros({4, 4});
    p.attention.wv = torch::zeros({4, 4});
    p.attention.wo = torch::zeros({4, 4});

    p.attention.bq = torch::zeros({4});
    p.attention.bk = torch::zeros({4});
    p.attention.bv = torch::zeros({4});
    p.attention.bo = torch::zeros({4});

    // FFN
    p.ffn.w1 = torch::zeros({8, 4});
    p.ffn.w2 = torch::zeros({4, 8});

    p.ffn.b1 = torch::zeros({8});
    p.ffn.b2 = torch::zeros({4});

    return p;
}

minillm::TransformerBlockParams make_zero_block();

int main() {
    minillm::ModelConfig model_config;

    model_config.vocab_size = 4;
    model_config.hidden_size = 4;
    model_config.num_heads = 2;
    model_config.num_layers = 1;
    model_config.intermediate_size = 8;
    model_config.rms_norm_eps = 1e-5;

    minillm::CausalLMParams params;

    params.decoder.embedding_weight = torch::eye(4);

    params.decoder.layers.push_back(
        make_zero_block()
    );

    params.final_norm_weight = torch::ones({4});

    params.lm_head_weight = torch::tensor({
        {0.0f, 0.0f, 0.0f, 1.0f},
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f}
    });

    minillm::CausalLM model(
        model_config,
        params
    );

    minillm::Generator generator(model);

    auto prompt = torch::tensor(
        {{0}},
        torch::TensorOptions().dtype(torch::kInt64)
    );

    minillm::GenerationConfig config;

    config.max_new_tokens = 6;
    config.sampling.mode =
        minillm::SamplingMode::Greedy;

    // TODO 15:
    // 不启用 EOS
    // 调用 generate()
    //
    // 预期：
    // [0,1,2,3,0,1,2]
    auto out15 = generator.generate(prompt, config);

    // TODO 16:
    // 设置 eos_token_id = 3
    // 再次调用 generate()
    //
    // 预期：
    // [0,1,2,3]
    config.eos_token_id = 3;
    auto out16 = generator.generate(prompt, config);

    // TODO 17:
    // 设置 max_new_tokens = 0
    //
    // 预期：
    // [0]
    config.max_new_tokens = 0;
    auto out17 = generator.generate(prompt, config);

    // TODO 18:
    // 检查原始 prompt 仍然保持不变
    auto prompt_before = torch::tensor(
        {{0}},
        torch::TensorOptions().dtype(torch::kInt64)
    );
    TORCH_CHECK(torch::equal(prompt, prompt_before),
                "prompt was mutated by generate()");

    // TODO 19:
    // 检查所有输出的 Shape、Dtype 和数值
    // 使用 torch::equal()
    auto expect15 = torch::tensor(
        {{0, 1, 2, 3, 0, 1, 2}},
        torch::TensorOptions().dtype(torch::kInt64)
    );
    auto expect16 = torch::tensor(
        {{0, 1, 2, 3}},
        torch::TensorOptions().dtype(torch::kInt64)
    );
    auto expect17 = torch::tensor(
        {{0}},
        torch::TensorOptions().dtype(torch::kInt64)
    );

    TORCH_CHECK(out15.sizes().equals(expect15.sizes()),
                "out15 shape mismatch: ", out15.sizes());
    TORCH_CHECK(out16.sizes().equals(expect16.sizes()),
                "out16 shape mismatch: ", out16.sizes());
    TORCH_CHECK(out17.sizes().equals(expect17.sizes()),
                "out17 shape mismatch: ", out17.sizes());

    TORCH_CHECK(out15.scalar_type() == torch::kInt64,
                "out15 must be Int64");
    TORCH_CHECK(out16.scalar_type() == torch::kInt64,
                "out16 must be Int64");
    TORCH_CHECK(out17.scalar_type() == torch::kInt64,
                "out17 must be Int64");

    TORCH_CHECK(torch::equal(out15, expect15),
                "out15 value mismatch");
    TORCH_CHECK(torch::equal(out16, expect16),
                "out16 value mismatch");
    TORCH_CHECK(torch::equal(out17, expect17),
                "out17 value mismatch");

    std::cout << "out15 (no EOS): " << out15 << "\n";
    std::cout << "out16 (EOS=3):  " << out16 << "\n";
    std::cout << "out17 (max=0):  " << out17 << "\n";

    std::cout << "All generation tests passed!\n";

    return 0;
}
