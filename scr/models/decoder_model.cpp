
#include "minillm/decoder_model.h"

#include <cmath>
#include <stdexcept>

namespace minillm {

DecoderModel::DecoderModel(
    const ModelConfig& config,
    const ModelParams& params
)
    : config_(config),
      embedding_(params.embedding_weight)
{
    // TODO 1：
    // 检查 config 中所有尺寸均大于 0
    // vocab_size
    // hidden_size
    // num_heads
    // num_layers
    // intermediate_size
    TORCH_CHECK(config_.hidden_size > 0 &&
                config_.intermediate_size > 0 &&
                config_.num_heads > 0 &&
                config_.num_layers > 0 &&
                config_.rms_norm_eps > 0 &&
                config_.vocab_size > 0,
                "config must greater than 0");
    // TODO 2：
    // 检查 hidden_size 能被 num_heads 整除
    // 检查 head_dim 为偶数
    // 检查 rms_norm_eps 有限且大于 0
    TORCH_CHECK(config_.hidden_size % config_.num_heads == 0 &&
                (config_.hidden_size / config_.num_heads) % 2 == 0 &&
                std::isfinite(config_.rms_norm_eps),
                "config has wrong hidden_size or num_heads or rms_norm_eps");
    // TODO 3：
    // 检查 embedding_weight Shape：
    // [vocab_size, hidden_size]
    TORCH_CHECK(params.embedding_weight.sizes().equals({config_.vocab_size,config_.hidden_size}),
                "embedding_weight shape are wrong");
    // TODO 4：
    // 检查 params.layers.size()
    // 是否等于 config.num_layers
    TORCH_CHECK(params.layers.size() == config_.num_layers,
                "params layers size must equals to num_layers");
    // TODO 5：
    // 使用 blocks_.reserve()
    // 为所有 TransformerBlock 提前申请容量
    blocks_.reserve(config_.num_layers);
    // TODO 6：
    // 遍历 params.layers
    const std::int64_t D = config_.hidden_size;
    const std::int64_t D_ff = config_.intermediate_size;

    for (const auto& layer : params.layers) {
        // 对每一层检查：
        // norm1_weight: [D]
        // norm2_weight: [D]
        // attention.wq: [D,D]
        // ffn.w1: [D_ff,D]
        // ffn.w2: [D,D_ff]
        TORCH_CHECK(layer.norm1_weight.sizes().equals({D}),
                    "layer.norm1_weight shape wrong");
        TORCH_CHECK(layer.norm2_weight.sizes().equals({D}),
                    "layer.norm2_weight shape wrong");
        TORCH_CHECK(layer.attention.wq.sizes().equals({D, D}),
                    "layer.attention.wq shape wrong");
        TORCH_CHECK(layer.ffn.w1.sizes().equals({D_ff, D}),
                    "layer.ffn.w1 shape wrong");
        TORCH_CHECK(layer.ffn.w2.sizes().equals({D, D_ff}),
                    "layer.ffn.w2 shape wrong");
        // 子模块内部的其他参数检查
        // 交给 TransformerBlock 自身

        // TODO 7：
        // 使用 blocks_.emplace_back()
        // 逐个构造 TransformerBlock
        // 传入 layer_params、num_heads 和 eps
        blocks_.emplace_back(layer,config.num_heads,config.rms_norm_eps);
    }
}

torch::Tensor DecoderModel::forward(
    const torch::Tensor& token_ids,
    std::int64_t position_offset
) const {
    // TODO 8：
    // 检查 token_ids 为二维 Tensor
    // 检查 CPU Int64
    // 检查输入非空
    // 检查 position_offset >= 0
    TORCH_CHECK(token_ids.dim() == 2,
                "token_ids dim should be 2");
    TORCH_CHECK(token_ids.device().is_cpu() && token_ids.dtype() == torch::kInt64,
                "token_ids should be CPU Int64");
    TORCH_CHECK(token_ids.numel() > 0,
                "token_ids should not be empty");
    TORCH_CHECK(position_offset >= 0,
                "position_offset should greater than 0 or equal to 0");
    // TODO 9：
    // 调用 embedding_.forward(token_ids)
    // 得到 hidden_states: [B,T,D]
    auto hidden_states = embedding_.forward(token_ids);
    // TODO 10：
    // 遍历 blocks_
    //
    // 将 hidden_states 输入当前 Block
    // 同时传入 position_offset
    // 用当前层的输出更新 hidden_states
    for(const auto& block : blocks_){
        hidden_states = block.forward(hidden_states,position_offset);
    }
    // TODO 11：
    // 返回最终 hidden_states
    return hidden_states;
}


torch::Tensor DecoderModel::forward_cached(
    const torch::Tensor& token_ids,
    KVCache& cache
) const {
    // TODO 35:
    // 检查 token_ids：
    // CPU Int64、二维且非空
    TORCH_CHECK(token_ids.dim() == 2,
                "token_ids dim should be 2");
    TORCH_CHECK(token_ids.device().is_cpu() && token_ids.dtype() == torch::kInt64,
                "token_ids should be CPU Int64");
    TORCH_CHECK(token_ids.numel() > 0,
                "token_ids should not be empty");
    // TODO 36:
    // 检查 cache.num_layers()
    // 与 config_.num_layers 一致
    TORCH_CHECK(cache.num_layers() == config_.num_layers,
                "cache num layers are not equal to config num layers");
    // TODO 37:
    // 获取整个模型的缓存长度
    // 验证各层历史缓存长度一致
    auto seq_len = cache.seq_len();
    // TODO 38:
    // 调用 embedding_.forward()
    // 只处理本轮输入的 token_ids
    auto hidden_states = embedding_.forward(token_ids);
    // TODO 39:
    // 使用带索引的 for 循环
    // 遍历 blocks_
    //
    // 每一层调用：
    // block.forward_cached(
    //     hidden_states,
    //     cache.layer(i)
    // )
    for(int i = 0;i<config_.num_layers;i++){
        hidden_states = blocks_[i].forward_cached(hidden_states,cache.layer(i));
    }
    // TODO 40:
    // 检查最终 cache.seq_len()
    // 等于原缓存长度 + token_ids.size(1)
    TORCH_CHECK(cache.seq_len() == seq_len + token_ids.size(1));
    // TODO 41:
    // 返回 hidden_states
    return hidden_states;
}

torch::Tensor DecoderModel::forward_paged(
    const torch::Tensor& token_ids,
    PagedKVCache& paged_cache,
    BlockTable& block_table
) const {
    // TODO 11: 校验输入并推进页表令牌计数
    TORCH_CHECK(token_ids.dim() == 2,
                "token_ids dim should be 2");
    TORCH_CHECK(token_ids.device().is_cpu() && token_ids.dtype() == torch::kInt64,
                "token_ids should be CPU Int64");
    TORCH_CHECK(token_ids.numel() > 0,
                "token_ids should not be empty");
    TORCH_CHECK(paged_cache.config().num_layers == config_.num_layers,
                "paged_cache num_layers mismatch");
    const std::int64_t num_new = token_ids.size(1);
    const std::int64_t start_pos = block_table.num_tokens();
    TORCH_CHECK(block_table.append_tokens(num_new),
                "no enough blocks to append tokens")
    // TODO 12: 逐层执行分页前向并校验长度
    auto hidden_states = embedding_.forward(token_ids);

    for(std::int64_t i = 0;i<config_.num_layers;i++){
        hidden_states = blocks_[i].forward_paged(hidden_states,paged_cache,i,block_table,start_pos);
    }
    TORCH_CHECK(block_table.num_tokens() == start_pos + num_new,
                "block_table token count mismatch");
    return hidden_states;
}
} // namespace minillm
