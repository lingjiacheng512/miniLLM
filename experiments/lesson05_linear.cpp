#include <torch/torch.h>
#include <iostream>

#include "minillm/linear.h"

int main() {
    // 输入 [2, 3]
    auto x = torch::tensor({
        {1.0f, 2.0f, 3.0f},
        {4.0f, 5.0f, 6.0f}
    });

    // 权重 [2, 3]：输出特征=2，输入特征=3
    auto w = torch::tensor({
        {1.0f, 0.0f, -1.0f},
        {0.0f, 1.0f, 1.0f}
    });

    // 偏置 [2]
    auto b = torch::tensor({1.0f, -2.0f});

    // 用自己实现的 Linear 类做前向
    minillm::Linear linear(w, b);
    auto y = linear.forward(x);

    std::cout << "Linear output:\n" << y << "\n";

    // 正确答案 [2, 2]
    auto expected = torch::tensor({
        {-1.0f, 3.0f},
        {-1.0f, 9.0f}
    });

    auto diff = torch::abs(y - expected);
    float max_error = diff.max().item<float>();
    std::cout << "max error: " << max_error << "\n";

    return 0;
}