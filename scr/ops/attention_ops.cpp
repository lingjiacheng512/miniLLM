#include <torch/torch.h>

namespace minillm {

torch::Tensor split_heads(
    const torch::Tensor& x,
    int64_t num_heads
) {
    // TODO 4：
    // 检查 x 是否为三维 Tensor
    TORCH_CHECK(x.dim() == 3,"x dim is not 3\n");
    // TODO 5：
    // 检查 num_heads > 0
    TORCH_CHECK(num_heads > 0,"num_heads is not greater than 0\n");
    // TODO 6：
    // 获取 B、T、D
    auto B = x.size(0);
    auto T = x.size(1);
    auto D = x.size(2);
    // TODO 7：
    // 检查 D 是否能被 num_heads 整除
    // 计算 head_dim = D / num_heads
    TORCH_CHECK(D % num_heads == 0,"D can't be divisible by num_heads\n");
    auto head_dim = D / num_heads;
    // TODO 8：
    // 使用 reshape()：
    // [B,T,D] -> [B,T,H,d]
    auto ans = x.reshape({B,T,num_heads,head_dim});
    // TODO 9：
    // 使用 transpose(1,2)：
    // [B,T,H,d] -> [B,H,T,d]
    ans = ans.transpose(1,2);
    return ans;
}
namespace {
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


torch::Tensor make_causal_mask(
    std::int64_t query_len,
    std::int64_t key_len
) {
    // TODO 1:
    // 检查 query_len > 0
    // 检查 key_len >= query_len
    TORCH_CHECK(query_len > 0,
                "query len must greater than 0");
    TORCH_CHECK(key_len >= query_len ,
                "key_len must not less than query len");
    // TODO 2:
    // 计算 past_len
    auto past_len = key_len - query_len;
    // TODO 3:
    // 使用 torch::arange()
    // 构造 q_positions: [query_len]
    auto q_positions = torch::arange(
        past_len,
        past_len + query_len,
        torch::TensorOptions()
            .dtype(torch::kInt64)
    );
    // TODO 4:
    // 构造 k_positions: [key_len]
    auto k_positions = torch::arange(
        0,
        key_len,
        torch::TensorOptions()
            .dtype(torch::kInt64)
    );
    // TODO 5:
    // 使用 unsqueeze() 和 Broadcasting
    // 得到 mask: [query_len, key_len]
    //
    // true 表示屏蔽
    q_positions = q_positions.unsqueeze(1);
    k_positions = k_positions.unsqueeze(0);
    auto mask = q_positions < k_positions;
    // TODO 6:
    // 返回 Bool Tensor
    return mask;
}


torch::Tensor causal_attention_with_past(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v
) {
    // TODO 7:
    // 检查 q、k、v 均为四维
    // 检查 CPU Float32
    // 检查 Tensor 非空且数值有限
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
                "q, k, v must be 4-dimensional");
    TORCH_CHECK(q.device().is_cpu() && k.device().is_cpu() && v.device().is_cpu(),
                "q, k, v must be on CPU");
    TORCH_CHECK(q.scalar_type() == torch::kFloat32 &&
                k.scalar_type() == torch::kFloat32 &&
                v.scalar_type() == torch::kFloat32,
                "q, k, v must be Float32");
    TORCH_CHECK(q.numel() > 0 && k.numel() > 0 && v.numel() > 0,
                "q, k, v must not be empty");
    TORCH_CHECK(torch::isfinite(q).all().item<bool>() &&
                torch::isfinite(k).all().item<bool>() &&
                torch::isfinite(v).all().item<bool>(),
                "q, k, v must contain only finite values");

    // TODO 8:
    // 检查 Batch、Head 和 Head Dimension 一致
    // 检查 k、v 的 Shape 完全一致
    TORCH_CHECK(q.size(0) == k.size(0) && q.size(1) == k.size(1) && q.size(3) == k.size(3),
                "q and k must match in Batch, Head and Head Dimension");
    TORCH_CHECK(k.sizes() == v.sizes(),
                "k and v must have identical shapes");

    // TODO 9:
    // 获取 T_q、T_k、head_dim
    // 检查 T_q <= T_k
    auto T_q = q.size(2);
    auto T_k = k.size(2);
    auto head_dim = q.size(3);
    TORCH_CHECK(T_q <= T_k,
                "key_len must not less than query len");
    // TODO 10:
    // 计算 scale = 1 / sqrt(head_dim)
    auto scale = 1.0 / sqrt(static_cast<double>(head_dim));
    // TODO 11:
    // 计算 Attention Scores
    //
    // [B,H,T_q,d] @ [B,H,d,T_k]
    // -> [B,H,T_q,T_k]
    auto scores = torch::matmul(q,k.transpose(-1,-2)) * scale;
    // TODO 12:
    // 调用 make_causal_mask(T_q, T_k)
    // 得到 [T_q,T_k]
    auto mask = make_causal_mask(T_q,T_k);
    // TODO 13:
    // 使用 masked_fill()
    // 将被屏蔽的位置设置为负无穷
    auto masked_scores = scores.masked_fill(
        mask,
        -std::numeric_limits<float>::infinity()
    );
    // TODO 14:
    // 调用之前实现的 stable_softmax()
    //
    // 得到 Attention Weights
    auto weight = stable_softmax(masked_scores);
    // TODO 15:
    // 与 v 执行矩阵乘法
    //
    // [B,H,T_q,T_k] @ [B,H,T_k,d]
    // -> [B,H,T_q,d]
    auto output = torch::matmul(weight,v);
    // TODO 16:
    // 返回 Attention Output
    return output;
}


} // namespace minillm