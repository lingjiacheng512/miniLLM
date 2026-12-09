
#include "minillm/sampler.h"

#include <cmath>
#include <stdexcept>

namespace minillm {

torch::Tensor sample_next_token(
    const torch::Tensor& logits,
    const SamplingConfig& config
) {
    // TODO 1:
    // 检查 logits 为二维 Tensor
    // Shape: [B,V]
    // CPU Float32
    // 非空且所有元素有限
    TORCH_CHECK(logits.dim() == 2, "logits must be a 2D tensor [B, V]");
    TORCH_CHECK(logits.size(0) > 0 && logits.size(1) > 0,
                "logits shape [B, V] must have B > 0 and V > 0");
    TORCH_CHECK(logits.device().is_cpu(), "logits must be on CPU");
    TORCH_CHECK(logits.scalar_type() == torch::kFloat32, "logits must be Float32");
    TORCH_CHECK(logits.numel() > 0, "logits must be non-empty");
    TORCH_CHECK(logits.isfinite().all().item<bool>(), "logits must contain only finite values");
    // TODO 2:
    // 如果 mode == SamplingMode::Greedy
    // 使用 argmax(-1, true)
    // 直接返回 [B,1]
    if(config.mode == SamplingMode::Greedy){
        return logits.argmax(-1,true);
    }
    // TODO 3:
    // 检查 mode == SamplingMode::Multinomial
    // 检查 temperature 有限且大于 0
    // 检查 top_k 在 [0,V] 范围内
    TORCH_CHECK(
        config.mode == SamplingMode::Multinomial,
        "unsupported sampling mode"
    );

    TORCH_CHECK(
        std::isfinite(config.temperature) &&
        config.temperature > 0.0,
        "temperature must be finite and positive"
    );

    TORCH_CHECK(
        config.top_k >= 0 &&
        config.top_k <= logits.size(-1),
        "top_k must be in [0, vocab_size]"
    );
    if(config.mode == SamplingMode::Multinomial){
        // TODO 4:
        // 计算 Temperature Scaling
        // scaled_logits = logits / temperature
        // 建议先减去每行最大值，减少溢出风险
        auto scaled_logits = logits.amax(-1,true);
        scaled_logits = (logits - scaled_logits) / config.temperature;
        if(config.top_k > 0){
            // TODO 5:
            // 如果 top_k > 0：
            //
            // 使用 torch::topk()
            // 得到 values 和 indices
            //
            // 对 values 执行 softmax
            // 使用 multinomial 采样
            // 使用 gather 恢复原始 Token ID
            // 返回 [B,1]
            auto [values,indices] = torch::topk(scaled_logits,config.top_k);
            auto probs = torch::softmax(values, -1);
            auto sampled = torch::multinomial(probs, 1);
            return indices.gather(-1,sampled);
        }else{
            // TODO 6:
            // 如果 top_k == 0：
            //
            // 对全部 scaled_logits 执行 softmax
            // 使用 multinomial 采样
            // 直接返回 Token ID
            auto probs = torch::softmax(scaled_logits,-1);
            return torch::multinomial(probs, 1);
        }
    }
}

} // namespace minillm
