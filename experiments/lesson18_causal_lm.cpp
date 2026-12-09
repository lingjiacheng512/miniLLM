
#include <torch/torch.h>
#include <iostream>
#include <cmath>

#include "minillm/causal_lm.h"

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
    torch::NoGradGuard no_grad;

    minillm::ModelConfig config;

    config.vocab_size = 5;
    config.hidden_size = 4;
    config.num_heads = 2;
    config.num_layers = 1;
    config.intermediate_size = 8;
    config.rms_norm_eps = 1e-5;

    minillm::CausalLMParams params;

    params.decoder.embedding_weight = torch::tensor({
        { 0.0f,  0.0f, 0.0f,  0.0f},
        { 1.0f, -1.0f, 1.0f, -1.0f},
        {-1.0f,  1.0f,-1.0f,  1.0f},
        { 2.0f,  0.0f, 2.0f,  0.0f},
        { 0.0f,  2.0f, 0.0f,  2.0f}
    });

    params.decoder.layers.push_back(
        make_zero_block()
    );

    params.final_norm_weight = torch::ones({4});

    params.lm_head_weight = torch::tensor({
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 1.0f},
        {1.0f, 1.0f, 1.0f, 1.0f}
    });

    minillm::CausalLM model(config, params);

    auto token_ids = torch::tensor(
        {{1, 2}},
        torch::TensorOptions().dtype(torch::kInt64)
    );

    // TODO 13：
    // 调用 model.forward(token_ids)
    // 得到 logits
    auto logits = model.forward(token_ids);

    float a = static_cast<float>(
        1.0 / std::sqrt(
            1.0 + config.rms_norm_eps
        )
    );

    // TODO 14：
    // 手动构建 expected Tensor
    //
    // Shape: [1,2,5]
    //
    // Token 0: [ a,-a, a,-a,0]
    // Token 1: [-a, a,-a, a,0]
    auto expected = torch::tensor({{
        {a, -a, a, -a,0.0f},
        {-a, a, -a, a,0.0f}
    }});
    // TODO 15：
    // 检查 logits Shape
    TORCH_CHECK(logits.sizes().equals(expected.sizes()));
    // TODO 16：
    // 检查最大绝对误差 < 1e-5
    auto max_error = torch::abs(logits - expected).max().item<float>();
    TORCH_CHECK(max_error < 1e-5,
                "max_error greater than 1e-5");
    // TODO 17：
    // 调用 model.forward_last(token_ids)
    // 检查 Shape 为 [1,5]
    auto last = model.forward_last(token_ids);
    // TODO 18：
    // 验证 forward_last 的结果与
    // 完整 logits 的最后一个位置一致
    TORCH_CHECK(torch::allclose(last,logits.select(1,-1)),
                "logits last token is not same as forward_last");
    // TODO 19：
    // 对最后一个位置的 logits 执行 argmax
    // 获取预测的 Token ID
    // logits: [1,2,5] -> 取最后位置 [1,5] -> argmax 沿 vocab 维 -> [1]
    auto predicted = last.argmax(-1);

    // TODO 20：
    // 打印所有结果和测试成功信息
    std::cout << "logits:\n" << logits << "\n";
    std::cout << "last token logits:\n" << logits.select(1, -1) << "\n";
    std::cout << "predicted token id: " << predicted.item<int64_t>() << "\n";
    std::cout << "max abs error: " << max_error << "\n";
    std::cout << "All tests passed!\n";

    return 0;
}
