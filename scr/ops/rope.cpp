
#include "minillm/rope.h"

#include <cmath>
#include <stdexcept>

namespace minillm {

torch::Tensor apply_rope(
    const torch::Tensor& x,
    std::int64_t position_offset
) {
    // TODO 1：
    // 检查 x.dim() == 4
    // 检查 x 是 CPU Float32
    // 检查所有维度均大于 0
    TORCH_CHECK(x.dim() == 4,
                "x has wrong dim");
    TORCH_CHECK(x.device().is_cpu() && x.dtype() == torch::kFloat32,
                "x should be CPU Float32");
    TORCH_CHECK(x.numel() > 0,
                "every dim must be > 0");
    // TODO 2：
    // 获取 B、H、T、d
    // 检查 d % 2 == 0
    // 检查 position_offset >= 0
    auto B = x.size(0);
    auto H = x.size(1);
    auto T = x.size(2);
    auto d = x.size(3);
    TORCH_CHECK(d % 2 == 0,
                "d % 2 should be 0");
    TORCH_CHECK(position_offset >= 0,
                "position_offset must >= 0");

    // TODO 3：
    // 计算 freq：
    // theta_j = pow(10000, -2*j/d)
    //
    // j = 0,1,...,d/2-1
    // freq Shape: [d/2]
    auto j = torch::arange(d / 2, torch::TensorOptions().dtype(torch::kFloat32));
    auto freq = torch::pow(10000.0, -2.0 * j / d);
    // TODO 4：
    // 生成 Token 的实际位置
    //
    // position_offset,
    // position_offset+1,
    // ...
    // position_offset+T-1
    //
    // positions Shape: [T]
    auto positions = torch::arange(position_offset,position_offset + T,
                    torch::TensorOptions().dtype(torch::kInt64));
    // TODO 5：
    // 计算 angles = positions * freq
    //
    // 使用 Broadcasting：
    // [T,1] * [1,d/2]
    //
    // 得到 [T,d/2]
    auto angles = positions.unsqueeze(1)*freq.unsqueeze(0);
    // TODO 6：
    // 计算 cos(angles)、sin(angles)
    // 调整 Shape 为 [1,1,T,d/2]
    // 方便与 Batch 和 Head 广播
    auto cos_angles = torch::cos(angles).reshape({1, 1, T, d / 2});
    auto sin_angles = torch::sin(angles).reshape({1, 1, T, d / 2});
    // TODO 7：
    // 将 x 拆成二维特征对：
    //
    // [B,H,T,d]
    // -> [B,H,T,d/2,2]
    auto n_x = x.reshape({B,H,T,d/2,2});
    // TODO 8：
    // 提取每组的 x_even、x_odd
    //
    // Shape: [B,H,T,d/2]
    auto x_even = n_x.select(-1,0);
    auto x_odd  = n_x.select(-1,1);
    // TODO 9：
    // 计算旋转后的两个分量：
    //
    // new_even = x_even*cos - x_odd*sin
    // new_odd  = x_even*sin + x_odd*cos
    auto new_even = x_even*cos_angles - x_odd*sin_angles;
    auto new_odd = x_even*sin_angles + x_odd*cos_angles;
    // TODO 10：
    // 使用 torch::stack() 重新组合
    // -> [B,H,T,d/2,2]
    //
    // 再 reshape 为 [B,H,T,d]
    auto ans = torch::stack({new_even,new_odd},-1);
    ans = ans.reshape({B,H,T,d});
    return ans;
}

} // namespace minillm
