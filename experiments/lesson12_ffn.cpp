
#include <torch/torch.h>
#include <iostream>

#include "minillm/feed_forward.h"
#include "minillm/tensor_ops.h"

int main() {
    minillm::FFNParams params;

    params.w1 = torch::cat({
        torch::eye(4),
        torch::zeros({4, 4})
    }, 0);

    params.w2 = torch::cat({
        torch::eye(4),
        torch::zeros({4, 4})
    }, 1);

    params.b1 = torch::zeros({8});
    params.b2 = torch::zeros({4});

    minillm::FeedForward ffn(params);

    auto x = torch::tensor({{
        {1.0f, -2.0f, 3.0f, -4.0f},
        {5.0f, 6.0f, -7.0f, -8.0f}
    }});

    auto expected_ffn = torch::tensor({{
        {1.0f, 0.0f, 3.0f, 0.0f},
        {5.0f, 6.0f, 0.0f, 0.0f}
    }});

    auto expected_residual = torch::tensor({{
        {2.0f, -2.0f, 6.0f, -4.0f},
        {10.0f, 12.0f, -7.0f, -8.0f}
    }});

    // TODO 13：
    // 调用 ffn.forward(x)
    // 得到 ffn_output
    auto ffn_output = ffn.forward(x);
    // TODO 14：
    // 验证 ffn_output Shape 为 [1,2,4]
    TORCH_CHECK(ffn_output.sizes().equals({1,2,4}),
                "ffn_output shape is wrong");
    // TODO 15：
    // 与 expected_ffn 比较
    // 最大绝对误差 < 1e-6
    auto diff = torch::abs(expected_ffn - ffn_output);
    auto max_error = torch::max(diff).item<float>();
    TORCH_CHECK(max_error < 1e-6,
                "ffn_output is differant than expected_ffn");
    // TODO 16：
    // 调用 residual_add(x, ffn_output)
    // 得到 residual_output
    auto residual_output = minillm::residual_add(x,ffn_output); 
    // TODO 17：
    // 与 expected_residual 比较
    // 最大绝对误差 < 1e-6
    auto r_diff = torch::abs(expected_residual - residual_output);
    auto r_max_error = torch::max(diff).item<float>();
    TORCH_CHECK(r_max_error < 1e-6,
                "residual_output is differant than expected_residual");
    return 0;
}
