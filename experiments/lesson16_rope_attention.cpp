
#include <torch/torch.h>
#include <iostream>
#include <cmath>

#include "minillm/multihead_attention.h"

int main() {
    minillm::AttentionParams params;

    params.wq = torch::zeros({4, 4});
    params.wk = torch::zeros({4, 4});

    params.bq = torch::tensor({
        1.0f, 0.0f, 1.0f, 0.0f
    });

    params.bk = params.bq.clone();

    params.wv = torch::eye(4);
    params.wo = torch::eye(4);

    params.bv = torch::zeros({4});
    params.bo = torch::zeros({4});

    minillm::MultiHeadAttention attention(
        params, 2
    );

    auto x = torch::tensor({{
        {10.0f, 0.0f, 30.0f, 0.0f},
        {0.0f, 20.0f, 0.0f, 40.0f}
    }});

    auto output = attention.forward(x, 0);

    // 独立计算理论 Attention Weight
    double s0 = std::cos(1.0) / std::sqrt(2.0);
    double s1 = 1.0 / std::sqrt(2.0);

    double a = std::exp(s0) /
        (std::exp(s0) + std::exp(s1));

    double b = 1.0 - a;

    // TODO 8：
    // 构建 expected Tensor
    // Token 0: [10, 0, 30, 0]
    // Token 1: [10*a, 20*b, 30*a, 40*b]
    // 注意 Tensor dtype 应为 Float32
    auto expected = torch::tensor(
        {{  10.0,     0.0,    30.0,     0.0},
         {10.0 * a, 20.0 * b, 30.0 * a, 40.0 * b}},
        torch::TensorOptions().dtype(torch::kFloat32)
    ).reshape({1, 2, 4});

    // TODO 9：
    // 检查 output Shape 为 [1,2,4]
    TORCH_CHECK(output.sizes().equals({1, 2, 4}),
                "output shape should be [1,2,4], got ", output.sizes());

    // TODO 10：
    // 检查 output 与 expected 的最大误差
    // 误差 < 1e-5
    auto max_err = (output - expected).abs().max().item<float>();
    TORCH_CHECK(max_err < 1e-5f,
                "output mismatch, max err = ", max_err);

    // TODO 11：
    // 打印输出与最大误差
    std::cout << "output:\n" << output << "\n";
    std::cout << "expected:\n" << expected << "\n";
    std::cout << "max_err = " << max_err << "\n";

    return 0;
}
