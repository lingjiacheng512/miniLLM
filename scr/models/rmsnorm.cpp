
#include "minillm/rmsnorm.h"

#include <stdexcept>

namespace minillm {

RMSNorm::RMSNorm(
    const torch::Tensor& weight,
    double eps
)
{
    // TODO 1：
    // 检查 weight 是一维 Tensor
    TORCH_CHECK(weight.dim() == 1,"weight不是一维Tensor\n");
    // TODO 2：
    // 检查 weight 至少包含一个元素
    TORCH_CHECK(weight.size(0) > 0,"weight 至少包含一个元素\n");
    // TODO 3：
    // 检查 eps > 0
    TORCH_CHECK(eps>0,"eps至少需要大于0\n");
    // 本节限定 Float32 CPU
    // 检查 weight 的 dtype 和 device
    TORCH_CHECK(weight.dtype() == torch::kFloat32 && weight.device().is_cpu(),
    "weight 的 dtype 和 device有问题\n"
    );
    weight_ = weight.clone();
    eps_ = eps;
}

// forward() 在下面实现


torch::Tensor RMSNorm::forward(
    const torch::Tensor& input
) const {
    // TODO 4：
    // 检查 input 至少有一个维度
    // input.dim() >= 1
    TORCH_CHECK(input.dim() > 0,"input 至少有一个维度\n");
    // TODO 5：
    // 检查最后一维是否等于 weight_ 的长度
    // input.size(-1) == weight_.size(0)
    TORCH_CHECK(input.size(-1) == weight_.size(0),"长度不匹配\n");
    // TODO 6：
    // 检查 input 是 Float32 CPU Tensor
    TORCH_CHECK(input.dtype() == torch::kFloat32 && input.device().is_cpu(),
    "input 的 dtype 和 device有问题\n"
    );
    // TODO 7：
    // 逐元素平方
    // 然后沿最后一维计算均值
    // 注意 keepdim = true
    auto mean_square = input.pow(2).mean(-1, true);
    // TODO 8：
    // 在平方均值上加 eps_
    // 计算 rsqrt()
    auto rms = torch::rsqrt(mean_square + eps_);
    // TODO 9：
    // input 乘以 rsqrt 结果
    // 再乘以 weight_
    // 返回归一化结果
    return input * rms * weight_;
}

} // namespace minillm
