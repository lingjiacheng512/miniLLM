
#pragma once

#include <torch/torch.h>

namespace minillm {

class Linear {
public:
    // 使用现有 Weight 和 Bias 创建 Linear
    Linear(
        const torch::Tensor& weight,
        const torch::Tensor& bias
    );

    // 执行前向计算
    torch::Tensor forward(
        const torch::Tensor& input
    ) const;

private:
    // 由 Linear 对象持有的参数
    torch::Tensor weight_;
    torch::Tensor bias_;
};

} // namespace minillm
