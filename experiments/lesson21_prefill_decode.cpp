#include <torch/torch.h>
#include <iostream>
#include <stdexcept>
#include <cmath>

#include "minillm/attention_ops.h"

// 最大绝对误差比较辅助
static void check_close(
    const torch::Tensor& actual,
    const torch::Tensor& expected,
    double tol
) {
    TORCH_CHECK(actual.sizes().equals(expected.sizes()),
                "shape mismatch");
    auto diff = (actual - expected).abs();
    auto max_err = diff.max().item<float>();
    TORCH_CHECK(max_err < tol,
                "max abs error ", max_err, " >= ", tol);
}

int main() {
    // ================= 十三、测试一：Causal Mask =================
    // 测试 A：普通 Prefill
    auto mask_a = minillm::make_causal_mask(3, 3);
    auto exp_a = torch::tensor(
        {{false, true,  true},
         {false, false, true},
         {false, false, false}},
        torch::TensorOptions().dtype(torch::kBool));
    TORCH_CHECK(mask_a.sizes().equals(torch::IntArrayRef({3, 3})),
                "mask_a wrong shape");
    TORCH_CHECK(mask_a.scalar_type() == torch::kBool,
                "mask_a wrong dtype");
    TORCH_CHECK(torch::equal(mask_a, exp_a), "mask_a wrong values");

    // 测试 B：单 Token Decode
    auto mask_b = minillm::make_causal_mask(1, 5);
    auto exp_b = torch::tensor(
        {{false, false, false, false, false}},
        torch::TensorOptions().dtype(torch::kBool));
    TORCH_CHECK(mask_b.sizes().equals(torch::IntArrayRef({1, 5})),
                "mask_b wrong shape");
    TORCH_CHECK(mask_b.scalar_type() == torch::kBool,
                "mask_b wrong dtype");
    TORCH_CHECK(torch::equal(mask_b, exp_b), "mask_b wrong values");

    // 测试 C：一次处理多个新增 Token
    auto mask_c = minillm::make_causal_mask(2, 5);
    auto exp_c = torch::tensor(
        {{false, false, false, false, true},
         {false, false, false, false, false}},
        torch::TensorOptions().dtype(torch::kBool));
    TORCH_CHECK(mask_c.sizes().equals(torch::IntArrayRef({2, 5})),
                "mask_c wrong shape");
    TORCH_CHECK(mask_c.scalar_type() == torch::kBool,
                "mask_c wrong dtype");
    TORCH_CHECK(torch::equal(mask_c, exp_c), "mask_c wrong values");

    // 非法输入：query_len > key_len
    {
        bool threw = false;
        try {
            (void)minillm::make_causal_mask(5, 4);
        } catch (const std::exception&) {
            threw = true;
        }
        TORCH_CHECK(threw, "query_len > key_len should throw");
    }
    // 非法输入：query_len == 0
    {
        bool threw = false;
        try {
            (void)minillm::make_causal_mask(0, 3);
        } catch (const std::exception&) {
            threw = true;
        }
        TORCH_CHECK(threw, "query_len == 0 should throw");
    }

    std::cout << "Test 1 (causal mask) passed\n";

    // ================= 十四、测试二：手动 Decode Attention =================
    auto q = torch::zeros({1, 1, 1, 2});
    auto k = torch::zeros({1, 1, 4, 2});
    auto v = torch::tensor({
        {2.0f,  4.0f},
        {4.0f,  8.0f},
        {6.0f, 12.0f},
        {8.0f, 16.0f}
    }).reshape({1, 1, 4, 2});

    // TODO 18：调用 causal_attention_with_past
    auto output = minillm::causal_attention_with_past(q, k, v);

    // TODO 19：构建 expected = [5,10]，shape [1,1,1,2]
    auto expected = torch::tensor({{5.0f, 10.0f}}).reshape({1, 1, 1, 2});

    // TODO 20：检查 Shape 和数值，最大绝对误差 < 1e-6
    check_close(output, expected, 1e-6);

    std::cout << "Test 2 (decode attention) passed\n";

    // ============ 十五、测试三：Prefill 与 Decode 一致性 ============
    torch::manual_seed(42);
    auto q5 = torch::randn({2, 2, 5, 4});
    auto k5 = torch::randn({2, 2, 5, 4});
    auto v5 = torch::randn({2, 2, 5, 4});

    // 方法 A：完整 Prefill
    auto full_output = minillm::causal_attention(q5, k5, v5);

    // TODO 21：用 narrow() 取最后一个 Query，保留序列维
    // [2,2,5,4] -> [2,2,1,4]
    auto q_last = q5.narrow(2, 4, 1);

    // TODO 22：调用 causal_attention_with_past，只算最后一个 Query
    auto decode_output = minillm::causal_attention_with_past(q_last, k5, v5);

    // TODO 23：从 full_output 取最后一个位置 [2,2,1,4]
    auto expected_last = full_output.narrow(2, 4, 1);

    // TODO 24：比较，最大绝对误差 < 1e-5
    check_close(decode_output, expected_last, 1e-5);

    // TODO 25：扩展到最后两个 Query [2,2,2,4]
    auto q_last_two = q5.narrow(2, 3, 2);
    auto decode_two = minillm::causal_attention_with_past(q_last_two, k5, v5);
    auto expected_two = full_output.narrow(2, 3, 2);
    check_close(decode_two, expected_two, 1e-5);

    std::cout << "Test 3 (prefill/decode consistency) passed\n";

    std::cout << "All lesson21 tests passed\n";
    return 0;
}