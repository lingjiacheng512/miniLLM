
#include <torch/torch.h>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <limits>

// 复用修改后的 Stable Softmax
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

torch::Tensor causal_attention(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v
) {
    // TODO 1：
    // 沿用 Lesson 9 的 Q/K/V 输入检查
    // 仍限定四维、相同 Shape、CPU Float32
    // 检查所有维度非零、输入元素均有限
    TORCH_CHECK(q.dim() == k.dim() && k.dim() == v.dim() && v.dim() == 4,
                "q,k,v have wrong dim");
    TORCH_CHECK(q.sizes().equals(k.sizes())&&k.sizes().equals(v.sizes())&&q.numel() > 0,
                "shapes are not equals");
    TORCH_CHECK(q.dtype() == torch::kFloat32 && q.device().is_cpu() 
                && k.dtype() == torch::kFloat32 && k.device().is_cpu()
                && v.dtype() == torch::kFloat32 && v.device().is_cpu(),
                "q,k,v have wrong dtype or device"
    );            
    // TODO 2：
    // 获取 T 和 head_dim
    // 计算 scale = 1 / sqrt(head_dim)
    auto T = q.size(2);
    auto head_dim = q.size(3);
    double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    // TODO 3：
    // 计算 Q @ K^T，并乘以 scale
    // scores: [B,H,T,T]
    auto scores = torch::matmul(q,k.transpose(-1,-2)) * scale;
    // TODO 4：
    // 构造 Bool Causal Mask
    // Shape [T,T]
    // 主对角线上方为 true
    auto mask = torch::triu(
        torch::ones(
            {T, T},
            torch::TensorOptions().dtype(torch::kBool)
        ),
        1
    );
    // TODO 5：
    // 使用 masked_fill() 把未来位置
    // 的 scores 设置为 -inf
    auto masked_scores = scores.masked_fill(
        mask,
        -std::numeric_limits<float>::infinity()
    );
    // TODO 6：
    // 调用修改后的 stable_softmax()
    // 得到 Attention Weights
    auto weights = stable_softmax(masked_scores);
    // TODO 7：
    // weights @ V
    // 返回 [B,H,T,d]
    return torch::matmul(weights,v);
}

torch::Tensor merge_heads(
    const torch::Tensor& x
) {
    // TODO 8：
    // 检查 x.dim() == 4
    TORCH_CHECK(x.dim() == 4,
    "x has wrong shape\n");
    // TODO 9：
    // 获取 B、H、T、d
    auto B = x.size(0);
    auto H = x.size(1);
    auto T = x.size(2);
    auto d = x.size(3);
    // TODO 10：
    // transpose(1,2)
    // [B,H,T,d] -> [B,T,H,d]
    return x.transpose(1,2).contiguous().view({B,T,H*d});
}

int main() {
    auto q = torch::eye(2)
        .reshape({1,1,2,2});

    auto k = torch::eye(2)
        .reshape({1,1,2,2});

    auto v = torch::tensor({
        {10.0f, 0.0f},
        {0.0f, 20.0f}
    }).reshape({1,1,2,2});

    auto output = causal_attention(q, k, v);

    auto expected = torch::tensor({
        {10.0f, 0.0f},
        {3.302385f, 13.395231f}
    }).reshape({1,1,2,2});

    // TODO 12：
    // 检查 output Shape
    TORCH_CHECK(output.sizes().equals({1,1,2,2}),
    "output has wrongs shape");
    // TODO 13：
    // 计算最大绝对误差
    // TORCH_CHECK 误差 < 1e-4
    auto diff = torch::abs(output - expected);
    auto max_error = diff.max().item<float>();
    TORCH_CHECK(max_error < 1e-4,
                "max error greater than 1e-4");
    // TODO 14：
    // 修改 V 中未来 Token 的值
    // 再运行 Attention
    // 验证 Token 0 的输出不变
    v = torch::tensor({
        {10.0f, 1.0f},
        {0.0f, 20.0f}
    }).reshape({1,1,2,2});
    auto diff_output = causal_attention(q,k,v);
    std::cout << output << "\n" << diff_output << "\n";

    return 0;
}
