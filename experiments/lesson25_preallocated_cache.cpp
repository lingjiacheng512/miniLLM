
#include <torch/torch.h>
#include <iostream>

#include "minillm/kv_cache.h"

int main() {
    torch::NoGradGuard no_grad;

    minillm::LayerKVCache cache(4);

    TORCH_CHECK(cache.empty());
    TORCH_CHECK(cache.capacity() == 4);

    auto k1 = torch::randn({1, 2, 2, 4});
    auto v1 = torch::randn({1, 2, 2, 4});

    cache.append(k1, v1);

    TORCH_CHECK(cache.seq_len() == 2);
    TORCH_CHECK(torch::equal(cache.key(), k1));
    TORCH_CHECK(torch::equal(cache.value(), v1));

    auto* key_addr = cache.key().data_ptr<float>();
    auto* value_addr = cache.value().data_ptr<float>();

    auto k2 = torch::randn({1, 2, 1, 4});
    auto v2 = torch::randn({1, 2, 1, 4});

    cache.append(k2, v2);

    TORCH_CHECK(cache.seq_len() == 3);

    // 检查历史数据与新增数据
    auto expected_k = torch::cat({k1, k2}, 2);
    auto expected_v = torch::cat({v1, v2}, 2);

    TORCH_CHECK(torch::equal(cache.key(), expected_k));
    TORCH_CHECK(torch::equal(cache.value(), expected_v));

    // 检查底层内存地址没有改变
    TORCH_CHECK(cache.key().data_ptr<float>() == key_addr);
    TORCH_CHECK(cache.value().data_ptr<float>() == value_addr);

    std::cout << "Append and address tests passed\n";

    // 测试缓存越界
    bool rejected = false;

    try {
        cache.append(k1, v1);
    } catch (const c10::Error&) {
        rejected = true;
    }

    TORCH_CHECK(rejected);
    TORCH_CHECK(cache.seq_len() == 3);
    TORCH_CHECK(torch::equal(cache.key(), expected_k));
    TORCH_CHECK(torch::equal(cache.value(), expected_v));

    std::cout << "Capacity check passed\n";

    // 测试恰好填满
    cache.append(k2, v2);
    TORCH_CHECK(cache.seq_len() == 4);

    // 测试内存复用
    cache.clear();

    TORCH_CHECK(cache.empty());
    TORCH_CHECK(cache.seq_len() == 0);
    TORCH_CHECK(cache.capacity() == 4);

    cache.append(k2, v2);

    TORCH_CHECK(cache.seq_len() == 1);
    TORCH_CHECK(torch::equal(cache.key(), k2));
    TORCH_CHECK(torch::equal(cache.value(), v2));

    TORCH_CHECK(cache.key().data_ptr<float>() == key_addr);
    TORCH_CHECK(cache.value().data_ptr<float>() == value_addr);

    std::cout << "Memory reuse test passed\n";
    std::cout << "ALL LESSON 25 TESTS PASSED\n";

    return 0;
}
