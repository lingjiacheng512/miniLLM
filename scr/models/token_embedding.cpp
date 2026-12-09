
#include "minillm/token_embedding.h"

#include <stdexcept>

namespace minillm {

TokenEmbedding::TokenEmbedding(
    const torch::Tensor& weight
)
    : weight_(weight.clone())
{
    // TODO 1：
    // 检查 weight_ 是二维 Tensor
    TORCH_CHECK(weight_.dim() == 2,
                "token embedding weight dim is not equals to 2");
    // TODO 2：
    // 获取 vocab_size_、hidden_size_
    // 确保两个维度都大于 0
    vocab_size_ = weight_.size(0);
    hidden_size_ = weight_.size(1);
    TORCH_CHECK(vocab_size_ > 0 && hidden_size_ > 0,
                "token embedding weight size should greater than 0");
    // TODO 3：
    // 检查 weight_ 是 CPU Float32
    TORCH_CHECK(weight_.device().is_cpu() && weight_.dtype() == torch::kFloat32,
                "token embedding weight should be CPU Float32");
    // TODO 4：
    // 检查 weight_ 中所有元素均为有限值
    TORCH_CHECK(torch::isfinite(weight_).all().item<bool>(),
                "token embedding weight has NaN/Inf");
}


torch::Tensor TokenEmbedding::forward(
    const torch::Tensor& token_ids
) const {
    // TODO 5：
    // 检查 token_ids.dim() == 2
    // Shape 应为 [B,T]
    TORCH_CHECK(token_ids.dim() == 2,
                "token_ids dim should equal to 2");
    
    // TODO 6：
    // 检查 token_ids 是 CPU Int64
    // 检查 B、T 均大于 0
    TORCH_CHECK(token_ids.device().is_cpu() &&
                token_ids.dtype() == torch::kInt64,
                "token_ids are not CPU Int64");
    TORCH_CHECK(token_ids.size(0) > 0 && token_ids.size(1) > 0,
                "B and T should greater than 0");
    // TODO 7：
    // 检查每个 Token ID 都在：
    // [0, vocab_size_) 范围内
    TORCH_CHECK(torch::all((token_ids >= 0) & (token_ids < vocab_size_)).item<bool>(),
                "token id out of range");
    // TODO 8：
    // 获取 B 和 T
    auto B = token_ids.size(0);
    auto T = token_ids.size(1);
    // TODO 9：
    // 将 token_ids reshape 为 [B*T]
    auto token_re = token_ids.reshape(B*T);
    // TODO 10：
    // 使用 torch::index_select()
    // 从 weight_ 中选取对应行
    // 得到 [B*T,D]
    auto result = torch::index_select(weight_, 0, token_re);

    // TODO 11：
    // reshape 为 [B,T,D]
    // 返回最终结果
    return result.reshape({B, T, hidden_size_});
}

} // namespace minillm
