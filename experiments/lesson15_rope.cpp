#include <torch/torch.h>
#include <cmath>
#include <iostream>

#include "minillm/rope.h"

int main() {
    // ==================== 测试一：位置 0 不改变向量 ====================
    // q Shape: [1,1,2,4]
    auto q = torch::tensor({{
        {
            {1.0f, 0.0f, 1.0f, 0.0f},
            {1.0f, 0.0f, 1.0f, 0.0f}
        }
    }});

    auto rotated = minillm::apply_rope(q, 0);

    // TODO 11：
    // rotated 的 Shape 与 q 完全一致
    TORCH_CHECK(q.sizes().equals(rotated.sizes()),
                "rotated shape are not equal to q");

    // TODO 12：
    // Token 0 的结果等于原始 Token 0
    TORCH_CHECK(torch::allclose(rotated[0][0][0],q[0][0][0]),
                "new token 0 should equal to token 0");

    // TODO 13：
    // Token 1 的结果与上面的理论值一致
    // 最大绝对误差 < 1e-5
    //
    // 理论值：{0.540302, 0.841471, 0.999950, 0.010000}
    auto err = (rotated[0][0][1] -
            torch::tensor({0.540302f, 0.841471f, 0.999950f, 0.010000f}))
           .abs().max().item<float>();
    TORCH_CHECK(err < 1e-5f, "token 1 are wrong");

    // ============ 测试二：RoPE 不改变向量的长度（范数保持） ============
    // before = (q * q).sum(-1)   [B,H,T]
    // after  = (rotated * rotated).sum(-1)
    auto before = (q * q).sum(-1);
    auto after = (rotated * rotated).sum(-1);
    // TODO 14：
    // 使用 torch::allclose()
    // 验证 before 和 after 近似相等
    // （随机输入、不同方向/长度也应成立）
    TORCH_CHECK(torch::allclose(before,after));

    // ========= 测试三：相同位置差 -> 相同的相对旋转关系 =========
    // q = k = [1,0,1,0]，Shape [1,1,1,4]
    // 理论 Score = cos(1) + cos(0.01) ≈ 1.540252
    

    // TODO 15：
    // 构造相同内容的 Q/K 向量
    auto Q = torch::tensor({1.0f,0.0f,1.0f,0.0f});
    auto K = torch::tensor({1.0f,0.0f,1.0f,0.0f});
    Q = Q.reshape({1,1,1,4});
    K = K.reshape({1,1,1,4});
    // TODO 16：
    // 验证位置 0、1 的点积
    auto r0 = minillm::apply_rope(Q,0);
    auto r1 = minillm::apply_rope(K,1);
    double ans1 = (r0*r1).sum().item<double>();
    TORCH_CHECK(std::abs(ans1 - 1.540252) < 1e-5);

    // TODO 17：
    // 验证位置 5、6 的点积
    auto r5 = minillm::apply_rope(Q,5);
    auto r6 = minillm::apply_rope(K,6);
    double ans2 = (r5*r6).sum().item<double>();
    TORCH_CHECK(std::abs(ans2 - 1.540252) < 1e-5);

    // TODO 18：
    // 验证两个点积相等
    TORCH_CHECK(std::abs(ans1 - ans2) < 1e-5);

    std::cout << "lesson15_rope: 全部测试通过\n";
    return 0;
}