
#include "minillm/generator.h"
#include "minillm/block_allocator.h"
#include "minillm/block_table.h"
#include "minillm/paged_kv_cache.h"

#include <stdexcept>
#include <chrono>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(
    Clock::time_point start,
    Clock::time_point end
) {
    return std::chrono::duration<
        double, std::milli
    >(end - start).count();
}

}

namespace minillm {

torch::Tensor Generator::generate(
    const torch::Tensor& prompt_ids,
    const GenerationConfig& config,
    GenerationStats* stats
) const {
    torch::NoGradGuard no_grad;

    const auto start_time = std::chrono::steady_clock::now();
    // TODO 7:
    // 检查 prompt_ids：
    // 二维 Tensor [1,T]
    // CPU Int64
    // T > 0
    // 所有 Token ID 在词表范围内
    TORCH_CHECK(prompt_ids.dim() == 2, "prompt_ids must be 2D [1, T]");
    TORCH_CHECK(prompt_ids.size(0) == 1, "prompt_ids batch must be 1");
    TORCH_CHECK(prompt_ids.size(1) > 0, "prompt_ids length T must be > 0");
    TORCH_CHECK(prompt_ids.device().is_cpu(), "prompt_ids must be on CPU");
    TORCH_CHECK(prompt_ids.scalar_type() == torch::kInt64,
                "prompt_ids must be Int64");
    const std::int64_t vocab_size = model_.vocab_size();
    TORCH_CHECK(torch::all((prompt_ids >= 0) & (prompt_ids < vocab_size)).item<bool>(),
                "prompt_ids contain out-of-vocab token");

    // TODO 8:
    // 检查 max_new_tokens >= 0
    // 如果 eos_token_id 存在
    // 检查 EOS ID 在词表范围内
    TORCH_CHECK(config.max_new_tokens >= 0,
                "max_new_tokens must be non-negative");
    if(config.eos_token_id.has_value()){
        TORCH_CHECK(config.eos_token_id >= 0 && config.eos_token_id < vocab_size,
                    "EOS_ID contain out_of_vocab token");
    }

    // TODO 1:
    // 如果 stats != nullptr
    // 重置 *stats 为 GenerationStats{}
    // 记录 prompt_tokens

    if(stats != nullptr){
        *stats = GenerationStats{};
        stats->prompt_tokens = prompt_ids.size(1);
    }
    // TODO 9:
    // clone prompt_ids
    // 得到当前完整序列 token_ids
    auto token_ids = prompt_ids.clone();

    Clock::time_point first_token_time;
    Clock::time_point last_token_time;

    std::int64_t generated_count = 0;

    for (std::int64_t step = 0;
         step < config.max_new_tokens;
         ++step) {
        // TODO 10:
        // 调用 model_.forward_last()
        // 传入当前完整 token_ids
        // position_offset = 0
        //
        // 得到 logits: [1,V]
        auto logits = model_.forward_last(token_ids,0); 
        // TODO 11:
        // 调用 sample_next_token()
        // 得到 next_token: [1,1]
        auto next_token = sample_next_token(logits,config.sampling); 
        // TODO 12:
        // 使用 torch::cat()
        // 沿 dim=1 追加 next_token
        token_ids = torch::cat({token_ids,next_token},1);

        // TODO 2:
        // 如果需要统计性能
        // 获取当前时刻
        //
        // 第一个 Token:
        // 记录 first_token_time
        //
        // 每个 Token:
        // 更新 last_token_time
        if (stats != nullptr && generated_count == 0) {
            first_token_time = Clock::now();
        }
        generated_count++;
        last_token_time = Clock::now();

        // TODO 13:
        // 如果 config.eos_token_id 存在
        // 获取 next_token 对应的 int64_t 数值
        // 如果等于 EOS，则 break
        if(config.eos_token_id.has_value()){
            auto next = next_token.item<int64_t>();
            if(next == config.eos_token_id){
                break;
            }
        }
    }

    const auto end_time = Clock::now();
    if (stats != nullptr) {

        // TODO 3:
        // 记录实际 generated_tokens
        stats->generated_tokens = generated_count;
        // TODO 4:
        // 计算 total_ms
        stats->total_ms = elapsed_ms(start_time,last_token_time);
        // TODO 5:
        // 如果 generated_count > 0
        // 计算 ttft_ms
        if(generated_count > 0){
            stats->ttft_ms = elapsed_ms(start_time,first_token_time);
        }
        // TODO 6:
        // 如果 generated_count > 1
        // 计算 tpot_ms
        if(generated_count > 1){
            stats->tpot_ms = elapsed_ms(first_token_time,last_token_time) / (generated_count-1);
        }
        // TODO 7:
        // 计算 tokens_per_second
        // 防止除以零
        if (stats->total_ms > 0.0) {
            stats->tokens_per_second =
                1000.0 * generated_count / stats->total_ms;
        } else {
            stats->tokens_per_second = 0.0;
        }
    }

    // TODO 14:
    // 返回完整 token_ids
    // 包含原始 Prompt 和新增 Token
    return token_ids;
}

torch::Tensor Generator::generate_cached(
    const torch::Tensor& prompt_ids,
    const GenerationConfig& config,
    GenerationStats* stats
) const {
    torch::NoGradGuard no_grad;

    const auto start_time = std::chrono::steady_clock::now();
    // TODO 49:
    // 复用原 generate() 的参数检查
    // Prompt Shape、Dtype、Token ID 范围
    // max_new_tokens 和 EOS 合法性
    TORCH_CHECK(prompt_ids.dim() == 2, "prompt_ids must be 2D [1, T]");
    TORCH_CHECK(prompt_ids.size(0) == 1, "prompt_ids batch must be 1");
    TORCH_CHECK(prompt_ids.size(1) > 0, "prompt_ids length T must be > 0");
    TORCH_CHECK(prompt_ids.device().is_cpu(), "prompt_ids must be on CPU");
    TORCH_CHECK(prompt_ids.scalar_type() == torch::kInt64,
                "prompt_ids must be Int64");
    const std::int64_t vocab_size = model_.vocab_size();
    TORCH_CHECK(torch::all((prompt_ids >= 0) & (prompt_ids < vocab_size)).item<bool>(),
                "prompt_ids contain out-of-vocab token");
    TORCH_CHECK(
        config.max_new_tokens >= 0,
        "max_new_tokens must be non-negative"
    );
    if(stats != nullptr){
        *stats = GenerationStats{};
        stats->prompt_tokens = prompt_ids.size(1);
    }

    if (config.eos_token_id.has_value()) {
        const auto eos_id = *config.eos_token_id;

        TORCH_CHECK(
            eos_id >= 0 && eos_id < vocab_size,
            "EOS token id is out of vocabulary"
        );
    }
    // TODO 50:
    // clone prompt_ids
    // 得到完整 token_ids
    auto token_ids = prompt_ids.clone();

    Clock::time_point first_token_time;
    Clock::time_point last_token_time;

    std::int64_t generated_count = 0;
    // TODO 51:
    // 创建当前请求独立的 KVCache
    // 层数通过 model_.num_layers() 获取

    const auto prompt_len = prompt_ids.size(1);

    std::int64_t capacity = 0;

    if (config.preallocate_kv_cache) {
        // TODO 13:
        // 计算生成阶段额外需要的缓存位置
        //
        // max_new_tokens > 0 时：
        // extra = max_new_tokens - 1
        //
        // 否则 extra = 0
        //
        // 检查 prompt_len + extra 不会溢出
        // 再计算 capacity
        auto extra = 0;
        if(config.max_new_tokens > 0){
            extra = config.max_new_tokens - 1;
        }
        TORCH_CHECK(prompt_len < INT64_MAX - extra,
                    "prompt_len + extra is too big");
        capacity = prompt_len + extra;
    }

    KVCache cache(
        model_.num_layers(),
        capacity
    );
    // TODO 52:
    // 设置 current_input 为完整 Prompt
    auto current_input = prompt_ids;
    for (std::int64_t step = 0;
         step < config.max_new_tokens;
         ++step) {

        // TODO 53:
        // 调用 model_.forward_last_cached()
        // 传入 current_input 和 cache
        auto logits = model_.forward_last_cached(current_input,cache);
        // TODO 54:
        // 调用 sample_next_token()
        // 得到 next_token: [1,1]
        auto next_token = sample_next_token(logits,config.sampling);
        // TODO 55:
        // 将 next_token 追加到 token_ids
        token_ids = torch::cat({token_ids,next_token},1);

        if (stats != nullptr && generated_count == 0) {
            first_token_time = Clock::now();
        }
        generated_count++;
        last_token_time = Clock::now();
        // TODO 56:
        // 检查 EOS
        // 如果达到 EOS，则 break
        if(config.eos_token_id.has_value()){
            auto next = next_token.item<int64_t>();
            if(next == config.eos_token_id){
                break;
            }
        }
        // TODO 57:
        // 将 current_input 设置为 next_token
        // 下一轮只处理一个 Token
        current_input = next_token;
    }

    const auto end_time = Clock::now();
    if (stats != nullptr) {

        // TODO 3:
        // 记录实际 generated_tokens
        stats->generated_tokens = generated_count;
        // TODO 4:
        // 计算 total_ms
        stats->total_ms = elapsed_ms(start_time,last_token_time);
        // TODO 5:
        // 如果 generated_count > 0
        // 计算 ttft_ms
        if(generated_count > 0){
            stats->ttft_ms = elapsed_ms(start_time,first_token_time);
        }
        // TODO 6:
        // 如果 generated_count > 1
        // 计算 tpot_ms
        if(generated_count > 1){
            stats->tpot_ms = elapsed_ms(first_token_time,last_token_time) / (generated_count-1);
        }
        // TODO 7:
        // 计算 tokens_per_second
        // 防止除以零
        if (stats->total_ms > 0.0) {
            stats->tokens_per_second =
                1000.0 * generated_count / stats->total_ms;
        } else {
            stats->tokens_per_second = 0.0;
        }
    }

    // TODO 58:
    // 返回完整 token_ids
    return token_ids;
}

torch::Tensor Generator::generate_paged(
    const torch::Tensor& prompt_ids,
    const GenerationConfig& config,
    GenerationStats* stats
) const {
    torch::NoGradGuard no_grad;

    // TODO 15: 校验生成配置并初始化分页组件  
    const auto start_time = std::chrono::steady_clock::now();
    // 复用原 generate() 的参数检查
    // Prompt Shape、Dtype、Token ID 范围
    // max_new_tokens 和 EOS 合法性
    TORCH_CHECK(prompt_ids.dim() == 2, "prompt_ids must be 2D [1, T]");
    TORCH_CHECK(prompt_ids.size(0) == 1, "prompt_ids batch must be 1");
    TORCH_CHECK(prompt_ids.size(1) > 0, "prompt_ids length T must be > 0");
    TORCH_CHECK(prompt_ids.device().is_cpu(), "prompt_ids must be on CPU");
    TORCH_CHECK(prompt_ids.scalar_type() == torch::kInt64,
                "prompt_ids must be Int64");
    const std::int64_t vocab_size = model_.vocab_size();
    TORCH_CHECK(torch::all((prompt_ids >= 0) & (prompt_ids < vocab_size)).item<bool>(),
                "prompt_ids contain out-of-vocab token");
    TORCH_CHECK(
        config.max_new_tokens >= 0,
        "max_new_tokens must be non-negative"
    );
    if(stats != nullptr){
        *stats = GenerationStats{};
        stats->prompt_tokens = prompt_ids.size(1);
    }

    if (config.eos_token_id.has_value()) {
        const auto eos_id = *config.eos_token_id;

        TORCH_CHECK(
            eos_id >= 0 && eos_id < vocab_size,
            "EOS token id is out of vocabulary"
        );
    }
    // TODO 50:
    // clone prompt_ids
    // 得到完整 token_ids
    auto token_ids = prompt_ids.clone();
    const auto& mcfg = model_.config();
    const std::int64_t num_layers = model_.num_layers();
    const std::int64_t num_heads = mcfg.num_heads;
    const std::int64_t head_dim = mcfg.hidden_size / mcfg.num_heads;
    const std::int64_t block_size = config.paged_block_size;
    const std::int64_t prompt_len = prompt_ids.size(1);
    TORCH_CHECK(config.paged_block_size > 0, "paged_block_size must be positive");
    const std::int64_t extra =
        (config.max_new_tokens > 0) ? (config.max_new_tokens - 1) : 0;
    TORCH_CHECK(
        prompt_len <= std::numeric_limits<std::int64_t>::max() - extra,
        "total_tokens overflow"
    );
    const std::int64_t total_tokens = prompt_len + extra;
    const std::int64_t num_blocks =
        (total_tokens - 1) / block_size + 1;

    minillm::BlockAllocator allocator(static_cast<std::size_t>(num_blocks));
    minillm::BlockTable block_table(&allocator, block_size);

    minillm::PagedKVCacheConfig paged_cfg;
    paged_cfg.num_layers = num_layers;
    paged_cfg.num_blocks = num_blocks;
    paged_cfg.num_heads  = num_heads;
    paged_cfg.block_size = block_size;
    paged_cfg.head_dim   = head_dim;
    minillm::PagedKVCache paged_cache(paged_cfg);

    Clock::time_point first_token_time;
    Clock::time_point last_token_time;

    std::int64_t generated_count = 0;
    // 创建当前请求独立的 KVCache
    // 层数通过 model_.num_layers() 获取

    // TODO 52:
    // 设置 current_input 为完整 Prompt
    auto current_input = prompt_ids;
    for (std::int64_t step = 0;
         step < config.max_new_tokens;
         ++step) {

        // TODO 53:
        // 调用 model_.forward_last_cached()
        // 传入 current_input 和 cache
        auto logits = model_.forward_last_paged(current_input,paged_cache,block_table);
        // TODO 54:
        // 调用 sample_next_token()
        // 得到 next_token: [1,1]
        auto next_token = sample_next_token(logits,config.sampling);
        // TODO 55:
        // 将 next_token 追加到 token_ids
        token_ids = torch::cat({token_ids,next_token},1);

        if (stats != nullptr && generated_count == 0) {
            first_token_time = Clock::now();
        }
        generated_count++;
        last_token_time = Clock::now();
        // TODO 56:
        // 检查 EOS
        // 如果达到 EOS，则 break
        if(config.eos_token_id.has_value()){
            auto next = next_token.item<int64_t>();
            if(next == config.eos_token_id){
                break;
            }
        }
        // TODO 57:
        // 将 current_input 设置为 next_token
        // 下一轮只处理一个 Token
        current_input = next_token;
    }

    const auto end_time = Clock::now();
    if (stats != nullptr) {

        // TODO 3:
        // 记录实际 generated_tokens
        stats->generated_tokens = generated_count;
        // TODO 4:
        // 计算 total_ms
        stats->total_ms = elapsed_ms(start_time,last_token_time);
        // TODO 5:
        // 如果 generated_count > 0
        // 计算 ttft_ms
        if(generated_count > 0){
            stats->ttft_ms = elapsed_ms(start_time,first_token_time);
        }
        // TODO 6:
        // 如果 generated_count > 1
        // 计算 tpot_ms
        if(generated_count > 1){
            stats->tpot_ms = elapsed_ms(first_token_time,last_token_time) / (generated_count-1);
        }
        // TODO 7:
        // 计算 tokens_per_second
        // 防止除以零
        if (stats->total_ms > 0.0) {
            stats->tokens_per_second =
                1000.0 * generated_count / stats->total_ms;
        } else {
            stats->tokens_per_second = 0.0;
        }
    }

    // TODO 58:
    // 返回完整 token_ids
    return token_ids;
    // TODO 16: 执行分页自回归循环并记录统计

}

} // namespace minillm
