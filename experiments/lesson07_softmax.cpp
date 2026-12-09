
#include <torch/torch.h>
#include <iostream>
#include <stdexcept>

torch::Tensor stable_softmax(
    const torch::Tensor& input
) {
    // TODO 1：
    // 检查 input 至少是一维
    // 检查 input 中至少有一个元素
    TORCH_CHECK(
        input.dim() >= 1,
        "input must have at least one dimension"
    );

    TORCH_CHECK(
        input.numel() > 0,
        "input must not be empty"
    );
    // 本节只支持 CPU Float32 Tensor
    // 检查所有输入元素均为有限值
    TORCH_CHECK(input.dtype() == torch::kFloat32 && input.device().is_cpu(),
    "input should be CPU Float32 Tensor\n");

    auto valid = torch::isfinite(input)
           | torch::isneginf(input);

    TORCH_CHECK(
        valid.all().item<bool>(),
        "Softmax contains invalid values"
    );
    auto has_valid_value = torch::isfinite(input).any(-1);

    TORCH_CHECK(
        has_valid_value.all().item<bool>(),
        "Softmax contains a fully masked row"
    );
    // TODO 3：
    // 沿最后一维求最大值
    // 注意 keepdim = true
    auto max_value = torch::amax(input,{-1},true);
    // TODO 4：
    // input 减去最大值
    // 利用 Broadcasting
    auto y = input - max_value;
    // TODO 5：
    // 对减去最大值的结果计算 exp()
    y = torch::exp(y);
    // TODO 6：
    // 沿最后一维求和
    // 注意 keepdim = true
    auto sum_value = y.sum(-1,true);
    // TODO 7：
    // exp 结果除以求和结果
    // 返回最终 Tensor
    auto ans = y / sum_value;
    return ans;
}


int main() {
    auto x = torch::tensor({
        {1.0f, 2.0f, 3.0f},
        {1000.0f, 1001.0f, 1002.0f},
        {0.0f, 0.0f, 0.0f}
    });

    auto y = stable_softmax(x);

    std::cout << "Our Softmax:\n"
              << y << "\n";

    // 官方参考实现，仅用于测试
    auto expected = torch::softmax(x, -1);

    // TODO 8：
    // 检查输出 Shape 与 input 一致
    TORCH_CHECK(x.sizes().equals(y.sizes()),
    "output shape is not same as input\n");

    // TODO 9：
    // 比较 y 和 expected
    // 计算最大绝对误差
    // 用 TORCH_CHECK 验证误差 < 1e-6
    auto diff = torch::abs(y - expected);
    auto max_error = diff.max().item<float>();
    TORCH_CHECK(max_error < 1e-6,"max_error greater than 1e-6\n");
    // TODO 10：
    // 检查 y 的元素全部有限
    TORCH_CHECK(y.isfinite().all().item<bool>(),"y has infinite item\n");
    // TODO 11：
    // 检查 y 每一行的和约等于 1
    auto row_sum = y.sum(-1);
    auto expected_ones = torch::ones_like(row_sum);
    TORCH_CHECK(torch::allclose(row_sum,expected_ones)," y\'s row sum is not 1\n");
    return 0;
}

