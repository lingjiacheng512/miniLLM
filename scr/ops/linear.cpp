
#include "minillm/linear.h"

#include <stdexcept>

namespace minillm {

Linear::Linear(
    const torch::Tensor& weight,
    const torch::Tensor& bias
)
    : weight_(weight.clone()),
      bias_(bias.clone())
{
    // TODO 1：
    // 检查 weight 是否为二维 Tensor
    TORCH_CHECK(weight_.dim() == 2,"weight格式不对\n");
    // TODO 2：
    // 检查 bias 是否为一维 Tensor
    TORCH_CHECK(bias_.dim() == 1,"bias格式不对\n");
    // TODO 3：
    // 检查 bias 的长度
    // 是否等于 weight 的输出特征数
    TORCH_CHECK(weight_.size(0) == bias_.size(0),"bias与weight格式不匹配\n");
}

// 后面继续实现 forward()

torch::Tensor Linear:: forward(
    const torch::Tensor& input
) const{
    TORCH_CHECK(input.dim() == 2 || input.dim() == 3,"input格式不对\n");
    TORCH_CHECK(input.size(-1) == weight_.size(1),"input与weight不匹配\n");
        
    auto y = matmul(input,weight_.transpose(0,1)) + bias_;
    return y;
};

} // namespace minillm
