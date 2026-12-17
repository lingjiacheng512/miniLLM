#include <cstdint>
#include <iostream>
#include <limits>
#include <torch/torch.h>

#include "minillm/block_allocator.h"
#include "minillm/block_table.h"
#include "minillm/kv_cache.h"
#include "minillm/paged_kv_cache.h"

int main() {
    torch::NoGradGuard no_grad;

    minillm::PagedKVCacheConfig cfg;
    cfg.num_layers = 2;
    cfg.num_blocks = 8;
    cfg.num_heads = 2;
    cfg.block_size = 4;
    cfg.head_dim = 4;

    // 1. 非法配置拦截
    bool caught_bad_cfg = false;
    try {
        auto bad = cfg;
        bad.block_size = 0;
        minillm::PagedKVCache invalid_cache(bad);
    } catch (const c10::Error&) {
        caught_bad_cfg = true;
    }
    TORCH_CHECK(caught_bad_cfg, "zero block_size must fail");

    minillm::PagedKVCache paged_cache(cfg);
    minillm::BlockAllocator allocator(static_cast<std::size_t>(cfg.num_blocks));

    // 2 * 2 * 8 * 2 * 4 * 4 * 4 = 4096 Bytes
    TORCH_CHECK(
        paged_cache.memory_bytes() == 4096,
        "memory_bytes mismatch"
    );

    // 2. 单请求 Prefill + Decode，与 LayerKVCache 逐位对齐
    minillm::BlockTable table_a(&allocator, cfg.block_size);
    minillm::KVCache ref_cache(cfg.num_layers, /*capacity=*/16);

    torch::manual_seed(42);
    auto prefill_k0 = torch::randn({1, 2, 5, 4});
    auto prefill_v0 = torch::randn({1, 2, 5, 4});
    auto prefill_k1 = torch::randn({1, 2, 5, 4});
    auto prefill_v1 = torch::randn({1, 2, 5, 4});

    std::int64_t start_pos = table_a.num_tokens();
    TORCH_CHECK(table_a.append_tokens(5), "append prefill tokens failed");
    paged_cache.write_kv(0, table_a, start_pos, prefill_k0, prefill_v0);
    paged_cache.write_kv(1, table_a, start_pos, prefill_k1, prefill_v1);
    ref_cache.layer(0).append(prefill_k0, prefill_v0);
    ref_cache.layer(1).append(prefill_k1, prefill_v1);

    // 连续 Decode 4 步，跨越 Block 边界（总长度 5 -> 9）
    for (int step = 0; step < 4; ++step) {
        auto dk0 = torch::randn({1, 2, 1, 4});
        auto dv0 = torch::randn({1, 2, 1, 4});
        auto dk1 = torch::randn({1, 2, 1, 4});
        auto dv1 = torch::randn({1, 2, 1, 4});

        start_pos = table_a.num_tokens();
        TORCH_CHECK(table_a.append_tokens(1), "append decode token failed");
        paged_cache.write_kv(0, table_a, start_pos, dk0, dv0);
        paged_cache.write_kv(1, table_a, start_pos, dk1, dv1);
        ref_cache.layer(0).append(dk0, dv0);
        ref_cache.layer(1).append(dk1, dv1);
    }

    TORCH_CHECK(
        torch::equal(paged_cache.gather_key(0, table_a), ref_cache.layer(0).key()),
        "layer 0 key mismatch against LayerKVCache"
    );
    TORCH_CHECK(
        torch::equal(paged_cache.gather_value(0, table_a), ref_cache.layer(0).value()),
        "layer 0 value mismatch against LayerKVCache"
    );
    TORCH_CHECK(
        torch::equal(paged_cache.gather_key(1, table_a), ref_cache.layer(1).key()),
        "layer 1 key mismatch against LayerKVCache"
    );
    TORCH_CHECK(
        torch::equal(paged_cache.gather_value(1, table_a), ref_cache.layer(1).value()),
        "layer 1 value mismatch against LayerKVCache"
    );

    // 3. 多请求交错分配物理块，验证离散存储隔离性
    minillm::BlockTable table_b(&allocator, cfg.block_size);
    auto req_b_k0 = torch::full({1, 2, 6, 4}, 7.5f);
    auto req_b_v0 = torch::full({1, 2, 6, 4}, -3.25f);

    TORCH_CHECK(table_b.append_tokens(6), "append req_b tokens failed");
    paged_cache.write_kv(0, table_b, 0, req_b_k0, req_b_v0);

    TORCH_CHECK(
        torch::equal(paged_cache.gather_key(0, table_b), req_b_k0),
        "req_b key mismatch"
    );
    TORCH_CHECK(
        torch::equal(paged_cache.gather_value(0, table_b), req_b_v0),
        "req_b value mismatch"
    );
    // 确认请求 B 写入未污染请求 A
    TORCH_CHECK(
        torch::equal(paged_cache.gather_key(0, table_a), ref_cache.layer(0).key()),
        "req_a key corrupted by req_b"
    );

    // 4. key_block() 零拷贝视图与 copy_block() 跨层复制测试
    const std::int64_t src_block = table_a.physical_block_id(0);
    minillm::BlockHandle dst_handle = allocator.allocate_handle();
    TORCH_CHECK(dst_handle.valid(), "allocate dst block failed");
    const std::int64_t dst_block = dst_handle.block_id();

    paged_cache.copy_block(src_block, dst_block);

    for (std::int64_t l = 0; l < cfg.num_layers; ++l) {
        auto src_k = paged_cache.key_block(l, src_block);
        auto dst_k = paged_cache.key_block(l, dst_block);
        auto src_v = paged_cache.value_block(l, src_block);
        auto dst_v = paged_cache.value_block(l, dst_block);

        TORCH_CHECK(src_k.sizes().equals({2, 4, 4}), "key_block shape mismatch");
        TORCH_CHECK(torch::equal(src_k, dst_k), "copied key block mismatch");
        TORCH_CHECK(torch::equal(src_v, dst_v), "copied value block mismatch");
    }

    // 修改 dst_block 不应影响 src_block
    paged_cache.key_block(0, dst_block).fill_(999.0f);
    TORCH_CHECK(
        !torch::equal(
            paged_cache.key_block(0, src_block),
            paged_cache.key_block(0, dst_block)
        ),
        "dst_block modification must not affect src_block"
    );

    // 5. 越界与非法数值拦截
    bool caught_oob = false;
    try {
        auto extra = torch::zeros({1, 2, 2, 4});
        paged_cache.write_kv(0, table_a, 8, extra, extra);
    } catch (const c10::Error&) {
        caught_oob = true;
    }
    TORCH_CHECK(caught_oob, "write beyond num_tokens must fail");

    bool caught_nan = false;
    try {
        auto nan_t = torch::full({1, 2, 1, 4}, std::numeric_limits<float>::quiet_NaN());
        auto ok_t = torch::zeros({1, 2, 1, 4});
        paged_cache.write_kv(0, table_a, 0, nan_t, ok_t);
    } catch (const c10::Error&) {
        caught_nan = true;
    }
    TORCH_CHECK(caught_nan, "NaN input must fail");

    std::cout << "ALL LESSON 29 TESTS PASSED\n";
    return 0;
}