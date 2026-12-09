#include <torch/torch.h>
#include <iostream>
#include <cmath>

#include "minillm/decoder_model.h"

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

int main() {
    torch::NoGradGuard no_grad;

    minillm::ModelConfig config;

    config.vocab_size = 5;
    config.hidden_size = 4;
    config.num_heads = 2;
    config.num_layers = 2;
    config.intermediate_size = 8;
    config.rms_norm_eps = 1e-5;

    minillm::ModelParams params;

    params.embedding_weight = torch::tensor({
        {0.0f,  0.0f, 0.0f,  0.0f},
        {1.0f, -1.0f, 1.0f, -1.0f},
        {-1.0f, 1.0f,-1.0f,  1.0f},
        {2.0f,  3.0f, 4.0f,  5.0f},
        {5.0f,  4.0f, 3.0f,  2.0f}
    });

    auto p0 = make_zero_block();
    auto p1 = make_zero_block();

    // TODO 12：
    // 修改 p0.ffn.b2
    // 使第一层 Block 执行 X + 1
    // w1/w2/b1 全零 -> fc1(x)=0 -> relu(0)=0 -> fc2=0，仅剩 b2
    // 令 b2 = ones 使 ffn_output 恒为 1，output = u + 1 = X + 1
    p0.ffn.b2 = torch::ones({4});

    // TODO 13：
    // 修改 p1.ffn.w1 和 w2
    // 使第二层 FFN 执行 ReLU
    // 使用 torch::cat() 构造权重
    // W1 = [I; I]  -> fc1(x) = [x; x]
    // W2 = [I, 0]  -> 只取上半部 relu(x)
    auto I = torch::eye(4);
    p1.ffn.w1 = torch::cat({I, I}, 0);                    // [8,4]
    p1.ffn.w2 = torch::cat({I, torch::zeros({4, 4})}, 1); // [4,8]

    // TODO 14：
    // 将 p0、p1 按顺序放入 params.layers
    params.layers.push_back(p0);
    params.layers.push_back(p1);

    minillm::DecoderModel model(config, params);

    auto token_ids = torch::tensor(
        {{1, 2}},
        torch::TensorOptions().dtype(torch::kInt64)
    );

    // TODO 15：
    // 调用 model.forward(token_ids)
    auto output = model.forward(token_ids);

    float a = static_cast<float>(
        2.0 + 2.0 / std::sqrt(
            2.0 + config.rms_norm_eps
        )
    );

    auto expected = torch::tensor({{
        {a, 0.0f, a, 0.0f},
        {0.0f, a, 0.0f, a}
    }});            

    // TODO 16：
    // 检查输出 Shape 为 [1,2,4]
    TORCH_CHECK(output.sizes().equals({1, 2, 4}),
                "output shape must be [1,2,4]");

    // TODO 17：
    // 计算最大绝对误差
    // 检查误差 < 1e-5
    float max_err = (output - expected).abs().max().item<float>();
    TORCH_CHECK(max_err < 1e-5f,
                "max abs error too large: ", max_err);

    // TODO 18：
    // 打印输出和最大误差
    std::cout << "output:\n" << output << "\n";
    std::cout << "max abs error: " << max_err << "\n";

    return 0;
}
