
#include <torch/torch.h>
#include <iostream>
#include <stdexcept>
#include <cmath>

// 复用 Lesson 7 的 Stable Softmax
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
    TORCH_CHECK(input.isfinite().all().item<bool>(),
    "input has non-finite value\n");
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

torch::Tensor scaled_dot_product_attention(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v
) {
    // TODO 1：
    // 检查 Q、K、V 都是四维 Tensor
    TORCH_CHECK(q.dim() == k.dim() && k.dim() == v.dim() && v.dim() == 4,
                "q,k,v have wrong dim");
    // TODO 2：
    // 检查三者的 Shape 一致
    // 本节限定 [B,H,T,d] 完全相同
    // 检查各维度均大于 0
    TORCH_CHECK(q.sizes().equals(k.sizes())&&k.sizes().equals(v.sizes())&&q.numel() > 0,
                "shapes are not equals");
    // TODO 3：
    // 检查三者均为 CPU Float32 Tensor
    TORCH_CHECK(q.dtype() == torch::kFloat32 && q.device().is_cpu() 
                && k.dtype() == torch::kFloat32 && k.device().is_cpu()
                && v.dtype() == torch::kFloat32 && v.device().is_cpu(),
                "q,k,v have wrong dtype or device"
    );
    // TODO 4：
    // 获取 head_dim = q.size(-1)
    // 计算 scale = 1 / sqrt(head_dim)
    auto head_dim = q.size(-1);
    double scale =1.0 / std::sqrt(static_cast<double>(head_dim));
    // TODO 5：
    // 对 K 的最后两个维度进行转置
    // 计算 scores = Q @ K^T
    // scores Shape: [B,H,T,T]
    auto k_t = k.transpose(-1,-2);
    auto scores = torch::matmul(q,k_t);
    // TODO 6：
    // 对 scores 进行缩放
    // 调用之前实现的 stable_softmax()
    // weights Shape: [B,H,T,T]
    scores = scores * scale;
    auto weights = stable_softmax(scores);
    // TODO 7：
    // weights 与 V 执行矩阵乘法
    // 输出 Shape: [B,H,T,d]
    auto ans = torch::matmul(weights,v);
    return ans;
}

int main() {

    // Q: [1,1,2,2]
    auto q = torch::eye(2)
        .reshape({1,1,2,2});

    // K: [1,1,2,2]
    auto k = torch::eye(2)
        .reshape({1,1,2,2});

    // V: [1,1,2,2]
    auto v = torch::tensor({
        {10.0f, 0.0f},
        {0.0f, 20.0f}
    }).reshape({1,1,2,2});

    // 调用自己实现的 Attention
    auto output =::scaled_dot_product_attention(q, k, v);

    std::cout << "Attention Output:\n"
              << output << "\n";

    auto expected = torch::tensor({
        {6.697615f, 6.604769f},
        {3.302385f, 13.395231f}
    }).reshape({1,1,2,2});

    // TODO 8：
    // 验证 output Shape 为 [1,1,2,2]
    TORCH_CHECK(output.sizes().equals({1,1,2,2}),
                "output has wrong shape");
    std::cout << "Output Shape:\n"
              << output.sizes() << "\n";
    // TODO 9：
    // 计算 output 与 expected 的最大绝对误差
    // 使用 TORCH_CHECK 检查误差 < 1e-4
    auto diff = torch::abs(output - expected);
    auto max_error = diff.max().item<float>();
    TORCH_CHECK(max_error < 1e-4,
                "max_error greater than 1e-4");
    // TODO 10：
    // 验证 output 全部是有限数值
    TORCH_CHECK(output.isfinite().all().item<bool>(),"output has infinite item\n");
    return 0;
}
