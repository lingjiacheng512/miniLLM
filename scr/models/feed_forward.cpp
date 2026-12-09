
#include "minillm/feed_forward.h"

#include <stdexcept>

namespace minillm {

FeedForward::FeedForward(
    const FFNParams& params
)
    : fc1_(params.w1, params.b1),
      fc2_(params.w2, params.b2),
      hidden_size_(params.w1.size(1)),
      intermediate_size_(params.w1.size(0))
{
    // TODO 1：
    // 检查 hidden_size_ > 0
    // 检查 intermediate_size_ > 0
    TORCH_CHECK(hidden_size_ > 0,
                "hidden_size must greater then 0");
    TORCH_CHECK(intermediate_size_ > 0,
                "intermediater_size must greater then 0");

    TORCH_CHECK(intermediate_size_ == params.w2.size(1),
                "w2 params are wrong");
    TORCH_CHECK(hidden_size_ == params.w2.size(0),
                "w2 params are wrong");
    // TODO 2：
    // 验证 W1 为 [D_ff, D]
    // 验证 W2 为 [D, D_ff]
    TORCH_CHECK(params.b1.size(0) == intermediate_size_,
                "b1 params are wrong");
    TORCH_CHECK(params.b2.size(0) == hidden_size_,
                "b2 params are wrong");   
    // TODO 3：
    // 验证 b1 为 [D_ff]
    // 验证 b2 为 [D]
    auto is_f32_cpu = [](const torch::Tensor& t) {
        return t.dtype() == torch::kFloat32 && t.device().is_cpu();
    };
    TORCH_CHECK(is_f32_cpu(params.w1) && is_f32_cpu(params.b1)
                && is_f32_cpu(params.w2) && is_f32_cpu(params.b2),
                "params are not CPU Float32");
    // TODO 4：
    // 验证 Weight 和 Bias 都是 CPU Float32
}

torch::Tensor FeedForward::forward(
    const torch::Tensor& input
) const {
    // TODO 5：
    // 检查 input.dim() == 3
    // 检查 input.size(-1) == hidden_size_
    // 检查输入不为空
    // 检查 CPU Float32
    TORCH_CHECK(input.dim() == 3,
                "input must be 3D [B, T, D]");
    TORCH_CHECK(input.size(-1) == hidden_size_,
                "input last dim must equal hidden_size");
    TORCH_CHECK(input.numel() > 0,
                "input must not be empty");
    TORCH_CHECK(input.dtype() == torch::kFloat32 && input.device().is_cpu(),
                "input must be CPU Float32");

    // TODO 6：
    // 调用 fc1_.forward(input)
    // 得到 [B,T,D_ff]
    auto h1 = fc1_.forward(input);
    // TODO 7：
    // 使用 torch::relu()
    // Shape 保持 [B,T,D_ff]
    auto r1 = torch::relu(h1);
    // TODO 8：
    // 调用 fc2_.forward()
    // 得到 [B,T,D]
    auto h2 = fc2_.forward(r1);
    // TODO 9：
    // 返回 FFN 结果
    return h2;
}

} // namespace minillm

 