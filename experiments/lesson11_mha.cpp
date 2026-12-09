
#include <torch/torch.h>
#include <iostream>

#include "minillm/multihead_attention.h"

int main() {
    minillm::AttentionParams params;

    // Q/K 投影全部为 0
    params.wq = torch::zeros({4, 4});
    params.wk = torch::zeros({4, 4});

    // V/Output Projection 为单位矩阵
    params.wv = torch::eye(4);
    params.wo = torch::eye(4);

    // 所有 Bias 为 0
    params.bq = torch::zeros({4});
    params.bk = torch::zeros({4});
    params.bv = torch::zeros({4});
    params.bo = torch::zeros({4});

    // 2 个 Attention Heads
    minillm::MultiHeadAttention attention(
        params, 2
    );

    auto x = torch::tensor({{
        {1.0f, 2.0f, 3.0f, 4.0f},
        {5.0f, 6.0f, 7.0f, 8.0f}
    }});

    // TODO 12:
    // 调用 attention.forward(x)
    auto output = attention.forward(x);

    auto expected = torch::tensor({{
        {1.0f, 2.0f, 3.0f, 4.0f},
        {3.0f, 4.0f, 5.0f, 6.0f}
    }});

    // TODO 13:
    // 检查输出 Shape 为 [1,2,4]
    TORCH_CHECK(output.sizes().equals({1,2,4}),
                "output has wrong shape\n");
    // TODO 14:
    // 计算与 expected 的最大绝对误差
    // 使用 TORCH_CHECK 验证误差 < 1e-6
    auto diff = torch::abs(output - expected);
    auto max_error = diff.max().item<float>();
    TORCH_CHECK(max_error < 1e-6,
                "max_error is greater than 1e-6\n");
    // TODO 15:
    // 修改输入中 Token 1 的特征
    // 再执行 attention.forward()
    // 验证 Token 0 的输出不受影响
    auto y = torch::tensor({{
        {1.0f, 2.0f, 3.0f, 4.0f},
        {500.0f, 600.0f, 700.0f, 800.0f}
    }});
    auto y_output = attention.forward(y);
    std::cout << output << "\n" ;
    std::cout << y_output << "\n";
    auto tok0_output = output.select(1, 0);     // [1,4]
    auto tok0_y      = y_output.select(1, 0);   // [1,4]

    auto d = torch::abs(tok0_output - tok0_y).max().item<float>();
    TORCH_CHECK(d < 1e-6, "token0 output changed");

    return 0;
}
