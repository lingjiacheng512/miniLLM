
#include <torch/torch.h>
#include <iostream>
#include <cmath>

#include "minillm/transformer_block.h"

int main() {
    minillm::TransformerBlockParams params;

    // 两个 RMSNorm
    params.norm1_weight = torch::ones({4});
    params.norm2_weight = torch::ones({4});

    // Attention 全零
    params.attention.wq = torch::zeros({4,4});
    params.attention.wk = torch::zeros({4,4});
    params.attention.wv = torch::zeros({4,4});
    params.attention.wo = torch::zeros({4,4});

    params.attention.bq = torch::zeros({4});
    params.attention.bk = torch::zeros({4});
    params.attention.bv = torch::zeros({4});
    params.attention.bo = torch::zeros({4});

    // FFN 全零：4 -> 8 -> 4
    params.ffn.w1 = torch::zeros({8,4});
    params.ffn.b1 = torch::zeros({8});
    params.ffn.w2 = torch::zeros({4,8});
    params.ffn.b2 = torch::zeros({4});

    minillm::TransformerBlock block(params, 2);

    auto x = torch::tensor({{
        { 1.0f, -1.0f,  1.0f, -1.0f},
        {-1.0f,  1.0f, -1.0f,  1.0f}
    }});

    // TODO 13：
    // 调用 block.forward(x)
    auto output = block.forward(x);
    // TODO 14：
    // 验证输出 Shape 为 [1,2,4]
    TORCH_CHECK(output.sizes().equals({1, 2, 4}),
                "output shape is wrong");
    // TODO 15：
    // 验证输出与 x 相等
    // 最大绝对误差 < 1e-6
    auto diff = torch::abs(output - x);
    auto max_error = diff.max().item<float>();
    TORCH_CHECK(max_error < 1e-6,
                "output differs from x");

    return 0;
}
