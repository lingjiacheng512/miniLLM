#include <torch/torch.h>
#include <iostream>
#include <stdexcept>

// 自己实现 Linear 前向计算
torch::Tensor linear_forward(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const torch::Tensor& bias
) {
    // TODO 1：
    // 检查 input 是否为二维 Tensor
    // 检查 weight 是否为二维 Tensor
    // 检查 bias 是否为一维 Tensor
    TORCH_CHECK(input.dim() == 2,"input格式错误\n");
    TORCH_CHECK(weight.dim() == 2,"weight格式错误\n");
    TORCH_CHECK(bias.dim() == 1,"bias格式错误\n");
    // TODO 2：
    // 验证输入特征维度与 weight 匹配
    // 验证 bias 长度等于输出特征数
    TORCH_CHECK(input.size(1) == weight.size(1),"格式不匹配\n");
    TORCH_CHECK(bias.size(0) == weight.size(0),"格式不匹配\n");
    // TODO 3：
    // 将 weight 转置
    // 计算 input 与转置后 weight 的矩阵乘法
    auto ans = torch::matmul(input, weight.transpose(0, 1));

    // TODO 4：
    // 加上 bias，返回最终结果
    return ans + bias;
}

int main() {

    // 输入 [2, 3]
    auto x = torch::tensor({
        {1.0f, 2.0f, 3.0f},
        {4.0f, 5.0f, 6.0f}
    });

    // 权重 [2, 3]
    auto w = torch::tensor({
        {1.0f, 0.0f, -1.0f},
        {0.0f, 1.0f, 1.0f}
    });

    // 偏置 [2]
    auto b = torch::tensor({
        1.0f, -2.0f
    });

    // 调用自己的 Linear
    auto y = linear_forward(x, w, b);

    std::cout << "Linear output:\n"
              << y << "\n";

    // 正确答案
    auto expected = torch::tensor({
        {-1.0f, 3.0f},
        {-1.0f, 9.0f}
    });

    // TODO 5：
    // 检查 y 的 Shape 是否为 [2,2]
    TORCH_CHECK(y.size(0) == 2 && y.size(1) == 2 && y.dim() == 2,"格式错误\n");
    // TODO 6：
    // 计算 y 与 expected 的最大绝对误差
    // 验证数值正确性
    auto diff = torch::abs(y - expected);
    float max_error = diff.max().item<float>();
    std::cout << "max error:" << max_error << "\n";
    return 0;
}
