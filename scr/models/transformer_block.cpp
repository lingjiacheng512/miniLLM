
#include "minillm/transformer_block.h"
#include "minillm/tensor_ops.h"

#include <stdexcept>

namespace minillm {

TransformerBlock::TransformerBlock(
    const TransformerBlockParams& params,
    std::int64_t num_heads,
    double eps
)
    : norm1_(params.norm1_weight, eps),
      attention_(params.attention, num_heads),
      norm2_(params.norm2_weight, eps),
      ffn_(params.ffn),
      hidden_size_(params.norm1_weight.size(0))
{
    // TODO 1：
    // 检查 hidden_size_ > 0
    // 检查 norm1_weight、norm2_weight
    // 都是长度为 D 的一维 Tensor
    TORCH_CHECK(hidden_size_ > 0,
                "hidden_size must greater than 0");
    auto D = params.norm1_weight.size(0);
    TORCH_CHECK(params.norm1_weight.dim() == 1 && 
                params.norm2_weight.dim() == 1 &&
                params.norm2_weight.size(0) == D,
                "weight has wrong params");
    // TODO 2：
    // 检查 Attention 的输入隐藏维度为 D
    // 例如 params.attention.wq 的 Shape 为 [D,D]
    TORCH_CHECK(params.attention.wq.sizes().equals({D,D}),
                "attention has wrong params");
    // TODO 3：
    // 检查 FFN 的输入隐藏维度为 D
    // 即 params.ffn.w1.size(1) == D
    // 同时确保 FFN 的输出维度也是 D
    TORCH_CHECK(params.ffn.w1.size(1) == D &&
                params.ffn.w2.size(0) == D,
                "ffn has wrong params");
    // TODO 4：
    // 检查 norm1_weight、norm2_weight
    // 都是 CPU Float32 Tensor
    auto is_f32_cpu = [](const torch::Tensor& t) {
        return t.dtype() == torch::kFloat32 && t.device().is_cpu();
    };
    TORCH_CHECK(is_f32_cpu(params.norm1_weight) && is_f32_cpu(params.norm2_weight),
                "params are not CPU Float32");
}


torch::Tensor TransformerBlock::forward(
    const torch::Tensor& input,
    std::int64_t position_offset
) const {
    // TODO 5：
    // 检查输入为 [B,T,D] 三维 Tensor
    // D == hidden_size_
    // B、T 均大于 0
    // CPU Float32
    TORCH_CHECK(input.dim() == 3 &&
                input.size(-1) == hidden_size_ &&
                input.size(0) > 0 && input.size(1) > 0,
                "input has wrong pramas");
    TORCH_CHECK(input.dtype() == torch::kFloat32 && input.device().is_cpu(),
                "input dtype must be KFloat32,device must be cpu");
    TORCH_CHECK(position_offset >= 0,
                "position_offset is illegal");
    // TODO 6：
    // 调用 norm1_.forward(input)
    // 得到 normalized_x
    auto normalized_x = norm1_.forward(input);
    // TODO 7：
    // 将 normalized_x 输入 attention_
    // 得到 attn_output
    auto attn_output = attention_.forward(normalized_x,position_offset);
    // TODO 8：
    // 使用 residual_add()
    // 计算 u = input + attn_output
    auto u = residual_add(input,attn_output);
    // TODO 9：
    // 对 u 调用 norm2_.forward()
    // 得到 normalized_u
    auto normalized_u = norm2_.forward(u);
    // TODO 10：
    // 将 normalized_u 输入 ffn_
    // 得到 ffn_output
    auto ffn_output = ffn_.forward(normalized_u);
    // TODO 11：
    // 使用 residual_add()
    // 计算 output = u + ffn_output
    auto output = residual_add(u,ffn_output);
    // TODO 12：
    // 返回 output
    return output;
}


torch::Tensor TransformerBlock::forward_cached(
    const torch::Tensor& input,
    LayerKVCache& cache
) const {
    // TODO 28:
    // 复用原 forward() 的输入检查
    TORCH_CHECK(input.dim() == 3 &&
                input.size(-1) == hidden_size_ &&
                input.size(0) > 0 && input.size(1) > 0,
                "input has wrong pramas");
    TORCH_CHECK(input.dtype() == torch::kFloat32 && input.device().is_cpu(),
                "input dtype must be KFloat32,device must be cpu");

    // TODO 29:
    // norm1_.forward(input)
    auto normalized_x = norm1_.forward(input);
    // TODO 30:
    // attention_.forward_cached()
    // 注意传入当前层的 cache
    auto attn_output = attention_.forward_cached(normalized_x,cache);
    // TODO 31:
    // 第一次 residual_add()
    auto u = residual_add(input,attn_output);
    // TODO 32:
    // norm2_.forward()
    auto normalized_u = norm2_.forward(u);
    // TODO 33:
    // ffn_.forward()
    auto ffn_output = ffn_.forward(normalized_u);
    // TODO 34:
    // 第二次 residual_add()
    // 返回最终结果
    return residual_add(u,ffn_output);
}

torch::Tensor TransformerBlock::forward_paged(
    const torch::Tensor& input,
    PagedKVCache& paged_cache,
    std::int64_t layer_idx,
    const BlockTable& block_table,
    std::int64_t start_pos
) const {
    // TODO 10: 校验输入并执行分页残差前向
    TORCH_CHECK(input.dim() == 3 &&
                input.size(-1) == hidden_size_ &&
                input.size(0) > 0 && input.size(1) > 0,
                "input has wrong pramas");
    TORCH_CHECK(input.dtype() == torch::kFloat32 && input.device().is_cpu(),
                "input dtype must be KFloat32,device must be cpu");
    auto normalized_x = norm1_.forward(input);

    auto attn_output = attention_.forward_paged(normalized_x,paged_cache,layer_idx,block_table,start_pos);

    auto u = residual_add(input,attn_output);

    auto normalized_u = norm2_.forward(u);

    auto ffn_output = ffn_.forward(normalized_u);

    return residual_add(u,ffn_output);
}

} // namespace minillm


