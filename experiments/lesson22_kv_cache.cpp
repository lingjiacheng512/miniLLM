#include <torch/torch.h>
#include <iostream>

#include "minillm/kv_cache.h"

void test_layer_cache() {
    minillm::LayerKVCache cache;

    // TODO 59:
    // 检查初始 empty() 为 true
    // seq_len() == 0
    TORCH_CHECK(cache.empty() && cache.seq_len() == 0,
                "cache must be empty");
    auto k1 = torch::arange(
        24,
        torch::TensorOptions().dtype(torch::kFloat32)
    ).reshape({1, 2, 3, 4});

    auto v1 = k1 + 100;

    // TODO 60:
    // append(k1, v1)
    // 检查缓存长度为 3
    // 检查 K/V Shape 和数值
    cache.append(k1, v1);
    TORCH_CHECK(cache.seq_len() == 3, "seq_len must be 3");
    TORCH_CHECK(cache.key().sizes().equals({1, 2, 3, 4}),
                "key shape must be [1,2,3,4]");
    TORCH_CHECK(cache.value().sizes().equals({1, 2, 3, 4}),
                "value shape must be [1,2,3,4]");
    TORCH_CHECK(torch::equal(cache.key(), k1), "key value mismatch");
    TORCH_CHECK(torch::equal(cache.value(), v1), "value value mismatch");

    auto k2 = torch::full({1, 2, 1, 4}, 99.0f);
    auto v2 = torch::full({1, 2, 1, 4}, 199.0f);

    // TODO 61:
    // append(k2, v2)
    // 检查缓存长度为 4
    // Shape 为 [1,2,4,4]
    cache.append(k2, v2);
    TORCH_CHECK(cache.seq_len() == 4, "seq_len must be 4");
    TORCH_CHECK(cache.key().sizes().equals({1, 2, 4, 4}),
                "key shape must be [1,2,4,4]");
    TORCH_CHECK(cache.value().sizes().equals({1, 2, 4, 4}),
                "value shape must be [1,2,4,4]");

    // TODO 62:
    // 使用 narrow 检查前 3 个位置
    // 是否与原始 k1、v1 一致
    auto first3_k = cache.key().narrow(2, 0, 3);
    auto first3_v = cache.value().narrow(2, 0, 3);
    TORCH_CHECK(torch::equal(first3_k, k1), "first 3 key mismatch");
    TORCH_CHECK(torch::equal(first3_v, v1), "first 3 value mismatch");

    // TODO 63:
    // 检查最后一个位置
    // 是否与 k2、v2 一致
    auto last_k = cache.key().narrow(2, 3, 1);
    auto last_v = cache.value().narrow(2, 3, 1);
    TORCH_CHECK(torch::equal(last_k, k2), "last key mismatch");
    TORCH_CHECK(torch::equal(last_v, v2), "last value mismatch");

    // TODO 64:
    // 修改 k1 和 k2
    // 验证缓存数据不受外部修改影响
    auto orig_k1 = k1.clone();
    auto orig_v1 = v1.clone();
    auto orig_k2 = k2.clone();
    auto orig_v2 = v2.clone();
    k1.fill_(0.0f);
    k2.fill_(0.0f);
    v1.fill_(0.0f);
    v2.fill_(0.0f);
    TORCH_CHECK(torch::equal(cache.key().narrow(2, 0, 3), orig_k1),
                "cache key must be isolated from k1");
    TORCH_CHECK(torch::equal(cache.value().narrow(2, 0, 3), orig_v1),
                "cache value must be isolated from v1");
    TORCH_CHECK(torch::equal(cache.key().narrow(2, 3, 1), orig_k2),
                "cache key must be isolated from k2");
    TORCH_CHECK(torch::equal(cache.value().narrow(2, 3, 1), orig_v2),
                "cache value must be isolated from v2");

    // TODO 65:
    // 调用 clear()
    // 检查缓存重新变为空
    cache.clear();
    TORCH_CHECK(cache.empty() && cache.seq_len() == 0,
                "cache must be empty after clear");

    std::cout << "Layer cache test passed\n";
}

int main() {
    torch::NoGradGuard no_grad;

    test_layer_cache();

    std::cout << "All tests passed\n";

    return 0;
}