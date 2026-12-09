
#include "minillm/rmsnorm.h"

#include <torch/torch.h>
#include <iostream>

int main() {
    auto x = torch::tensor({
        {3.0f, 4.0f},
        {0.0f, 0.0f}
    });

    auto weight = torch::tensor({
        1.0f, 2.0f
    });

    minillm::RMSNorm norm(weight, 1e-5);

    auto y = norm.forward(x);

    std::cout << "Output:\n" << y << "\n";

    auto expected = torch::tensor({
        {0.848528f, 2.262741f},
        {0.0f, 0.0f}
    });

    // TODO 10：
    // 检查输出 Shape 是否仍为 [2,2]
    TORCH_CHECK(y.dim() == 2 && y.size(0) == 2 && y.size(1) == 2,
        "输出Shape有问题\n"
    );
    // TODO 11：
    // 计算最大绝对误差
    // 使用 TORCH_CHECK 验证误差小于 1e-5
    auto diff = torch::abs(y - expected);
    float max_error = diff.max().item<float>();
    TORCH_CHECK(max_error < 1e-5,"误差过大\n");
    // TODO 12：
    // 检查输出是否全部为有限数值
    // 提示：torch::isfinite(y).all()
    TORCH_CHECK(torch::isfinite(y).all().item<bool>(),"输出不全为有限数值\n");
    return 0;
}
