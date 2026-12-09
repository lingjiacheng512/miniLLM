
#include <torch/torch.h>
#include <iostream>
#include <stdexcept>

#include "minillm/linear.h"

// 将 [B,T,D] 转换为 [B,H,T,d]
torch::Tensor split_heads(
    const torch::Tensor& x,
    int64_t num_heads
) {
    // TODO 4：
    // 检查 x 是否为三维 Tensor
    TORCH_CHECK(x.dim() == 3,"x dim is not 3\n");
    // TODO 5：
    // 检查 num_heads > 0
    TORCH_CHECK(num_heads > 0,"num_heads is not greater than 0\n");
    // TODO 6：
    // 获取 B、T、D
    auto B = x.size(0);
    auto T = x.size(1);
    auto D = x.size(2);
    // TODO 7：
    // 检查 D 是否能被 num_heads 整除
    // 计算 head_dim = D / num_heads
    TORCH_CHECK(D % num_heads == 0,"D can't be divisible by num_heads\n");
    auto head_dim = D / num_heads;
    // TODO 8：
    // 使用 reshape()：
    // [B,T,D] -> [B,T,H,d]
    auto ans = x.reshape({B,T,num_heads,head_dim});
    // TODO 9：
    // 使用 transpose(1,2)：
    // [B,T,H,d] -> [B,H,T,d]
    ans = ans.transpose(1,2);
    return ans;
}

int main() {
    // [B=1, T=3, D=4]
    auto x = torch::tensor({
        {
            {1.0f, 2.0f, 3.0f, 4.0f},
            {5.0f, 6.0f, 7.0f, 8.0f},
            {9.0f, 10.0f, 11.0f, 12.0f}
        }
    });

    // Q：不改变特征
    auto wq = torch::eye(4);

    // K：每个特征乘以 2
    auto wk = 2.0f * torch::eye(4);

    // V：交换相邻特征
    auto wv = torch::tensor({
        {0.0f, 1.0f, 0.0f, 0.0f},
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 1.0f},
        {0.0f, 0.0f, 1.0f, 0.0f}
    });

    auto bias = torch::zeros({4});

    minillm::Linear q_proj(wq, bias);
    minillm::Linear k_proj(wk, bias);
    minillm::Linear v_proj(wv, bias);

    // TODO 10：
    // 分别调用三个 Linear.forward(x)
    // 得到 q_linear、k_linear、v_linear
    // 它们的 Shape 都应该是 [1,3,4]
    auto q_linear = q_proj.forward(x);
    auto k_linear = k_proj.forward(x);
    auto v_linear = v_proj.forward(x);
    // TODO 11：
    // 使用 split_heads() 处理三个输出
    // num_heads = 2
    auto q_head = split_heads(q_linear,2);
    auto k_head = split_heads(k_linear,2);
    auto v_head = split_heads(v_linear,2);
    // TODO 12：
    // 验证 Q/K/V 的 Shape 均为 [1,2,3,2]
    TORCH_CHECK(
        q_head.sizes().equals({1,2,3,2})
        && k_head.sizes().equals({1,2,3,2})
        && v_head.sizes().equals({1,2,3,2}),
        "wrong shapes\n"
    );
    // TODO 13：
    // 检查数值结果
    std::cout << "q:" << q_head << "\n";
    std::cout << "k:" << k_head << "\n";
    std::cout << "v:" << v_head << "\n";
    return 0;
}