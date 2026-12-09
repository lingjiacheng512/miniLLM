
#include <torch/torch.h>
#include <iostream>

#include "minillm/token_embedding.h"

int main() {

    auto weight = torch::tensor({
        {0.0f, 0.0f, 0.0f, 0.0f},
        {1.0f, 10.0f, 100.0f, 1000.0f},
        {2.0f, 20.0f, 200.0f, 2000.0f},
        {3.0f, 30.0f, 300.0f, 3000.0f},
        {4.0f, 40.0f, 400.0f, 4000.0f}
    });

    minillm::TokenEmbedding embedding(weight);

    auto token_ids = torch::tensor(
        {{2, 0, 2}, {4, 1, 3}},
        torch::TensorOptions().dtype(torch::kInt64)
    );

    // TODO 12：
    // 调用 embedding.forward(token_ids)
    auto x = embedding.forward(token_ids);
    // TODO 13：
    // 验证输出 Shape 为 [2,3,4]
    TORCH_CHECK(x.sizes().equals({2,3,4}));
    // TODO 14：
    // 手动构建 expected Tensor
    // 使用 torch::allclose()
    // 验证全部 Embedding 数值正确
    auto expected = torch::tensor({
        {2.0f, 20.0f, 200.0f, 2000.0f},
        {0.0f,  0.0f,   0.0f,    0.0f},
        {2.0f, 20.0f, 200.0f, 2000.0f},
        {4.0f, 40.0f, 400.0f, 4000.0f},
        {1.0f, 10.0f, 100.0f, 1000.0f},
        {3.0f, 30.0f, 300.0f, 3000.0f}
    }).reshape({2, 3, 4});
    TORCH_CHECK(torch::allclose(x, expected), "embedding values mismatch");

    // TODO 15：
    // 验证 Token ID 相同时，Embedding 相同
    // 本例两个 ID=2
    TORCH_CHECK(torch::allclose(x[0][0], x[0][2]), "same token id embedding should match");

    return 0;
}
