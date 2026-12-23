
#include "minillm/multihead_attention.h"
#include "minillm/attention_ops.h"
#include "minillm/rope.h"
#include "minillm/paged_attention.h"
namespace minillm {

MultiHeadAttention::MultiHeadAttention(
    const AttentionParams& params,
    std::int64_t num_heads
)
    : q_proj_(params.wq, params.bq),
      k_proj_(params.wk, params.bk),
      v_proj_(params.wv, params.bv),
      out_proj_(params.wo, params.bo),
      num_heads_(num_heads),
      hidden_size_(params.wq.size(1))
{
    // TODO 1:
    // 检查 num_heads_ > 0
    TORCH_CHECK(num_heads_ > 0,
                "nums_head is illegal\n");

    // TODO 2:
    // 检查 hidden_size_ > 0
    // 并且 hidden_size_ 能被 num_heads_ 整除
    TORCH_CHECK(hidden_size_ >0 && hidden_size_ % num_heads_ == 0,
                "hidden_size is illegal\n");
    // TODO 3:
    // 检查四个 Weight 都是 [D,D]
    // 其中 D = hidden_size_
    auto is_dd = [D = hidden_size_](const torch::Tensor& w) {
        return w.dim() == 2 && w.size(0) == D && w.size(1) == D;
    };
    TORCH_CHECK(
        is_dd(params.wq) && is_dd(params.wk) &&
        is_dd(params.wv) && is_dd(params.wo),
        "weights must be [D,D]"
    );

    // TODO 4:
    // 检查所有 Weight、Bias
    // 都是 CPU Float32 Tensor
    auto is_f32_cpu = [](const torch::Tensor& t) {
        return t.dtype() == torch::kFloat32 && t.device().is_cpu();
    };
    TORCH_CHECK(
        is_f32_cpu(params.wq) && is_f32_cpu(params.wk) &&
        is_f32_cpu(params.wv) && is_f32_cpu(params.wo) &&
        is_f32_cpu(params.bq) && is_f32_cpu(params.bk) &&
        is_f32_cpu(params.bv) && is_f32_cpu(params.bo),
        "weights and bias must be CPU Float32"
    );
    auto head_dim = hidden_size_ / num_heads_;
    TORCH_CHECK(head_dim % 2 == 0,
                "head_dim should be even");
}


torch::Tensor MultiHeadAttention::forward(
    const torch::Tensor& input,
    std::int64_t position_offset
) const {
    // TODO 5:
    // 检查 input.dim() == 3
    // 检查 input.size(-1) == hidden_size_
    // 检查 input 是 CPU Float32
    // 本节不允许空 Batch 或空序列
    TORCH_CHECK(input.dim() == 3,
                "input dim must be 3");
    TORCH_CHECK(input.size(-1) == hidden_size_,
                "input size(-1) must equal hidden_size");
    TORCH_CHECK(input.dtype() == torch::kFloat32 && input.device().is_cpu(),
                "input must be CPU Float32");
    TORCH_CHECK(input.size(0) > 0 && input.size(1) > 0,
                "input must not have empty batch or sequence");
    TORCH_CHECK(position_offset >= 0,
                "position_offset is illegal");

    // TODO 6:
    // 分别执行：
    // q_proj_.forward(input)
    // k_proj_.forward(input)
    // v_proj_.forward(input)
    auto q = q_proj_.forward(input);
    auto k = k_proj_.forward(input);
    auto v = v_proj_.forward(input);
    // 得到 Q、K、V
    // Shape: [B,T,D]

    // TODO 7:
    // 调用 split_heads()
    // 将 Q、K、V 转为 [B,H,T,d]
    q = minillm::split_heads(q,num_heads_);
    k = minillm::split_heads(k,num_heads_);
    v = minillm::split_heads(v,num_heads_);

    q = minillm::apply_rope(q,position_offset);
    k = minillm::apply_rope(k,position_offset);
    // TODO 8:
    // 调用 causal_attention()
    // 得到 context: [B,H,T,d]
    auto context = causal_attention(q,k,v);
    // TODO 9:
    // 调用 merge_heads()
    // 得到 merged: [B,T,D]
    auto merged = minillm::merge_heads(context);
    // TODO 10:
    // 调用 out_proj_.forward()
    // 得到 output: [B,T,D]
    auto output = out_proj_.forward(merged);
    // TODO 11:
    // 返回最终 output
    return output;
}

torch::Tensor MultiHeadAttention::forward_cached(
    const torch::Tensor& input,
    LayerKVCache& cache
) const {
    // TODO 19:
    // 复用普通 forward() 的输入检查
    // input: [B,T_new,D]
    // CPU Float32、非空
    // Hidden Size 匹配
    TORCH_CHECK(input.dim() == 3,
                "input dim must be 3");
    TORCH_CHECK(input.size(-1) == hidden_size_,
                "input size(-1) must equal hidden_size");
    TORCH_CHECK(input.dtype() == torch::kFloat32 && input.device().is_cpu(),
                "input must be CPU Float32");
    TORCH_CHECK(input.size(0) > 0 && input.size(1) > 0,
                "input must not have empty batch or sequence");
    // TODO 20:
    // 获取 append 之前的缓存长度
    // past_len
    auto past_len = cache.seq_len();
    // TODO 21:
    // 调用 q_proj_、k_proj_、v_proj_
    // 得到 q、k、v
    auto q = q_proj_.forward(input);
    auto k = k_proj_.forward(input);
    auto v = v_proj_.forward(input);
    // TODO 22:
    // 调用 split_heads()
    //
    // [B,T_new,D]
    // -> [B,H,T_new,d]
    q = minillm::split_heads(q,num_heads_);
    k = minillm::split_heads(k,num_heads_);
    v = minillm::split_heads(v,num_heads_);
    // TODO 23:
    // 对 q 和 k 应用 RoPE
    // position_offset = past_len
    //
    // 不要对 v 应用 RoPE
    q = minillm::apply_rope(q,past_len);
    k = minillm::apply_rope(k,past_len);
    // TODO 24:
    // 将旋转后的 k 和未旋转的 v
    // 追加到当前 LayerKVCache
    cache.append(k,v);
    // TODO 25:
    // 调用 causal_attention_with_past()
    //
    // q:             [B,H,T_new,d]
    // cache.key():   [B,H,L,d]
    // cache.value(): [B,H,L,d]
    auto context = causal_attention_with_past(q,cache.key(),cache.value());
    // TODO 26:
    // merge_heads()
    //
    // [B,H,T_new,d] -> [B,T_new,D]
    auto merged = merge_heads(context);
    // TODO 27:
    // 调用 out_proj_.forward()
    // 返回结果
    return out_proj_.forward(merged);
}

torch::Tensor MultiHeadAttention::forward_paged(
    const torch::Tensor& input,
    PagedKVCache& paged_cache,
    std::int64_t layer_idx,
    const BlockTable& block_table,
    std::int64_t start_pos
) const {
    // TODO 7: 校验输入投影并应用旋转编码
    TORCH_CHECK(input.dim() == 3,
                "input dim must be 3");
    TORCH_CHECK(input.size(-1) == hidden_size_,
                "input size(-1) must equal hidden_size");
    TORCH_CHECK(input.dtype() == torch::kFloat32 && input.device().is_cpu(),
                "input must be CPU Float32");
    TORCH_CHECK(input.size(0) > 0 && input.size(1) > 0,
                "input must not have empty batch or sequence");

    auto q = q_proj_.forward(input);
    auto k = k_proj_.forward(input);
    auto v = v_proj_.forward(input);

    q = minillm::split_heads(q,num_heads_);
    k = minillm::split_heads(k,num_heads_);
    v = minillm::split_heads(v,num_heads_);

    q = minillm::apply_rope(q,start_pos);
    k = minillm::apply_rope(k,start_pos);
    // TODO 8: 写入分页缓存并执行分页注意力
    paged_cache.write_kv(layer_idx,block_table,start_pos,k,v);

    auto context = paged_attention_fused(q,paged_cache,layer_idx,block_table);
    // TODO 9: 合并多头并完成输出线性投影
    auto merged = minillm::merge_heads(context);
    return out_proj_.forward(merged);
}

} // namespace minillm
