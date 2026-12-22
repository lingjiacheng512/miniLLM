
#include "minillm/causal_lm.h"

#include <stdexcept>

namespace minillm {

CausalLM::CausalLM(
    const ModelConfig& config,
    const CausalLMParams& params
)
    : config_(config),
      decoder_(config, params.decoder),
      final_norm_(
          params.final_norm_weight,
          config.rms_norm_eps
      ),
      lm_head_(
          params.lm_head_weight,
          torch::zeros(
              {config.vocab_size},
              params.lm_head_weight.options()
          )
      )
{
    // TODO 1：
    // 检查 final_norm_weight 的 Shape
    // 必须为 [hidden_size]
    TORCH_CHECK(params.final_norm_weight.sizes().equals({config.hidden_size}),
                "final_norm_weight shape must be [hidden_size]");
    // TODO 2：
    // 检查 lm_head_weight 的 Shape
    // 必须为 [vocab_size, hidden_size]
    TORCH_CHECK(params.lm_head_weight.sizes().equals({config.vocab_size,config.hidden_size}),
                "lm_head_weight shap must be [vocab_size,hidden_size]");
    // TODO 3：
    // 检查两个 Weight 均为 CPU Float32
    TORCH_CHECK(params.final_norm_weight.dtype() == torch::kFloat32 &&
                params.final_norm_weight.device().is_cpu() &&
                params.lm_head_weight.dtype() == torch::kFloat32 &&
                params.lm_head_weight.device().is_cpu(),
                "weight must be CPU Float32");
}


torch::Tensor CausalLM::forward(
    const torch::Tensor& token_ids,
    std::int64_t position_offset
) const {
    // TODO 4：
    // 调用 decoder_.forward()
    // 传入 token_ids 和 position_offset
    //
    // 得到 [B,T,D]
    auto DE = decoder_.forward(token_ids,position_offset);
    // TODO 5：
    // 调用 final_norm_.forward()
    //
    // 得到 [B,T,D]
    auto FI = final_norm_.forward(DE);
    // TODO 6：
    // 调用 lm_head_.forward()
    //
    // 得到 [B,T,V]
    auto LM = lm_head_.forward(FI);
    // TODO 7：
    // 返回 logits
    // 不要执行 softmax
    return LM;
}

torch::Tensor CausalLM::forward_last(
    const torch::Tensor& token_ids,
    std::int64_t position_offset
) const {
    // TODO 8：
    // 调用 decoder_.forward()
    //
    // hidden_states: [B,T,D]
    auto DE = decoder_.forward(token_ids,position_offset);
    // TODO 9：
    // 使用 select()
    // 选择最后一个 Token 的 Hidden State
    //
    // [B,T,D] -> [B,D]
    auto last_token = DE.select(1,-1);
    // TODO 10：
    // 调用 final_norm_.forward()
    //
    // [B,D] -> [B,D]
    last_token = final_norm_.forward(last_token);
    // TODO 11：
    // 调用 lm_head_.forward()
    //
    // [B,D] -> [B,V]
    last_token = lm_head_.forward(last_token);
    // TODO 12：
    // 返回最后一个位置的 Logits
    return last_token;
}

torch::Tensor CausalLM::forward_cached(
    const torch::Tensor& token_ids,
    KVCache& cache
) const {
    // TODO 42:
    // 调用 decoder_.forward_cached()
    auto decoder = decoder_.forward_cached(token_ids,cache);
    // TODO 43:
    // 调用 final_norm_.forward()
    auto final = final_norm_.forward(decoder);
    // TODO 44:
    // 调用 lm_head_.forward()
    // 返回本轮所有位置的 logits
    auto output = lm_head_.forward(final);
    return output;
}

torch::Tensor CausalLM::forward_last_cached(
    const torch::Tensor& token_ids,
    KVCache& cache
) const {
    // TODO 45:
    // 调用 decoder_.forward_cached()
    auto decoder = decoder_.forward_cached(token_ids,cache);
    // TODO 46:
    // select 最后一个位置
    // [B,T_new,D] -> [B,D]
    auto last_token = decoder.select(1,-1);
    // TODO 47:
    // Final RMSNorm
    last_token = final_norm_.forward(last_token);
    // TODO 48:
    // LM Head
    // 返回 [B,V]
    last_token = lm_head_.forward(last_token);
    return last_token;
}

torch::Tensor CausalLM::forward_paged(
    const torch::Tensor& token_ids,
    PagedKVCache& paged_cache,
    BlockTable& block_table
) const {
    // TODO 13: 调用解码器分页前向并输出词表
    auto decoder = decoder_.forward_paged(token_ids,paged_cache,block_table);

    auto final = final_norm_.forward(decoder);

    auto output = lm_head_.forward(final);
    return output;
}

torch::Tensor CausalLM::forward_last_paged(
    const torch::Tensor& token_ids,
    PagedKVCache& paged_cache,
    BlockTable& block_table
) const {
    // TODO 14: 切片末位状态并输出词表分布
    auto decoder = decoder_.forward_paged(token_ids,paged_cache,block_table);

    auto last_token = decoder.select(1,-1);

    last_token = final_norm_.forward(last_token);

    last_token = lm_head_.forward(last_token);
    return last_token;
}

} // namespace minillm
