#include "minillm/tensor_ops.h"

namespace minillm {

torch::Tensor residual_add(
    const torch::Tensor& input,
    const torch::Tensor& branch_output
) {
    // TODO 10：检查 Shape 一致
    TORCH_CHECK(input.sizes().equals(branch_output.sizes()),
                "input shape are not equals");
    // TODO 11：检查 dtype 和 device 一致
    TORCH_CHECK(input.is_cpu() == branch_output.is_cpu() &&
                input.dtype() == branch_output.dtype(),
                "dtype or device are not equals");
    // TODO 12：返回 input + branch_output
    return input + branch_output;
}

} // namespace minillm