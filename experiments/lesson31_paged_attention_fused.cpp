#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>
#include <torch/torch.h>

#include "minillm/attention_ops.h"
#include "minillm/block_allocator.h"
#include "minillm/block_table.h"
#include "minillm/causal_lm.h"
#include "minillm/generator.h"
#include "minillm/paged_attention.h"
#include "minillm/paged_kv_cache.h"

namespace {

void check_close(
    const torch::Tensor& actual,
    const torch::Tensor& expected,
    double tol,
    const char* label
) {
    TORCH_CHECK(
        actual.sizes().equals(expected.sizes()),
        label, " shape mismatch"
    );
    TORCH_CHECK(
        actual.device().is_cpu() && actual.scalar_type() == torch::kFloat32,
        label, " must be CPU Float32"
    );
    TORCH_CHECK(
        torch::isfinite(actual).all().item<bool>(),
        label, " contains NaN or Inf"
    );
    const double max_err =
        (actual - expected).abs().max().item<double>();
    TORCH_CHECK(
        max_err < tol,
        label, " max_err=", max_err, " >= ", tol
    );
}

minillm::TransformerBlockParams make_random_block(
    std::int64_t hidden_size,
    std::int64_t intermediate_size
) {
    minillm::TransformerBlockParams p;
    p.norm1_weight = torch::randn({hidden_size});
    p.norm2_weight = torch::randn({hidden_size});
    p.attention.wq = torch::randn({hidden_size, hidden_size});
    p.attention.wk = torch::randn({hidden_size, hidden_size});
    p.attention.wv = torch::randn({hidden_size, hidden_size});
    p.attention.wo = torch::randn({hidden_size, hidden_size});
    p.attention.bq = torch::randn({hidden_size});
    p.attention.bk = torch::randn({hidden_size});
    p.attention.bv = torch::randn({hidden_size});
    p.attention.bo = torch::randn({hidden_size});
    p.ffn.w1 = torch::randn({intermediate_size, hidden_size});
    p.ffn.b1 = torch::randn({intermediate_size});
    p.ffn.w2 = torch::randn({hidden_size, intermediate_size});
    p.ffn.b2 = torch::randn({hidden_size});
    return p;
}

} // namespace

int main() {
    torch::NoGradGuard no_grad;
    at::set_num_threads(1);

    // 1. 打乱物理块 [5, 2, 7]：全模式 + 非连续 query + 极端大数值对齐
    {
        minillm::PagedKVCacheConfig cfg{2, 8, 2, 4, 4};
        minillm::PagedKVCache paged_cache(cfg);
        minillm::BlockAllocator allocator(8);

        std::vector<minillm::BlockHandle> hold;
        for (int i = 0; i < 8; ++i) {
            hold.push_back(allocator.allocate_handle());
        }
        hold[7].reset();
        hold[2].reset();
        hold[5].reset();

        minillm::BlockTable table(&allocator, cfg.block_size);
        TORCH_CHECK(table.append_tokens(9), "append failed");
        TORCH_CHECK(
            table.physical_block_ids() == std::vector<std::int64_t>({5, 2, 7}),
            "expected scrambled blocks [5, 2, 7]"
        );
        hold.clear();

        torch::manual_seed(2026);
        auto k_l1 = torch::randn({1, 2, 9, 4});
        auto v_l1 = torch::randn({1, 2, 9, 4});
        paged_cache.write_kv(1, table, 0, k_l1, v_l1);

        // 1a. 常规连续输入：Decode / Chunked Prefill / Full Prefill
        for (std::int64_t tq : {1, 3, 9}) {
            auto q = torch::randn({1, 2, tq, 4});
            auto ref = minillm::paged_attention(q, paged_cache, 1, table);
            auto fused = minillm::paged_attention_fused(q, paged_cache, 1, table);
            check_close(fused, ref, 1e-5, "contiguous fused vs ref");
        }

        // 1b. 非连续视图输入（模拟 split_heads 后的 transpose 视图）
        {
            auto q_non_contig = torch::randn({1, 5, 2, 4}).transpose(1, 2);
            TORCH_CHECK(!q_non_contig.is_contiguous(), "test setup must be non-contiguous");
            auto ref = minillm::paged_attention(q_non_contig, paged_cache, 1, table);
            auto fused = minillm::paged_attention_fused(q_non_contig, paged_cache, 1, table);
            check_close(fused, ref, 1e-5, "non-contiguous query alignment");
        }

        // 1c. 极端大数值稳定性
        {
            auto q_big = torch::randn({1, 2, 3, 4}) * 50.0f;
            auto ref = minillm::paged_attention(q_big, paged_cache, 1, table);
            auto fused = minillm::paged_attention_fused(q_big, paged_cache, 1, table);
            check_close(fused, ref, 1e-4, "large score fused stability");
        }
    }

    // 2. 端到端整网验证（验证 MultiHeadAttention::forward_paged 已切到融合版）
    {
        torch::manual_seed(42);
        minillm::ModelConfig cfg;
        cfg.vocab_size = 16;
        cfg.hidden_size = 8;
        cfg.num_heads = 2;
        cfg.num_layers = 2;
        cfg.intermediate_size = 16;
        cfg.rms_norm_eps = 1e-5;

        minillm::CausalLMParams params;
        params.decoder.embedding_weight =
            torch::randn({cfg.vocab_size, cfg.hidden_size});
        for (std::int64_t i = 0; i < cfg.num_layers; ++i) {
            params.decoder.layers.push_back(
                make_random_block(cfg.hidden_size, cfg.intermediate_size)
            );
        }
        params.final_norm_weight = torch::randn({cfg.hidden_size});
        params.lm_head_weight =
            torch::randn({cfg.vocab_size, cfg.hidden_size});

        minillm::CausalLM model(cfg, params);
        minillm::Generator generator(model);

        auto prompt = torch::tensor({{1, 3, 5, 7, 9, 2, 4}}, torch::kInt64);
        minillm::GenerationConfig gen_cfg;
        gen_cfg.max_new_tokens = 12;
        gen_cfg.eos_token_id = std::nullopt;
        gen_cfg.sampling.mode = minillm::SamplingMode::Greedy;
        gen_cfg.preallocate_kv_cache = true;
        gen_cfg.paged_block_size = 4;

        auto prealloc_out = generator.generate_cached(prompt, gen_cfg);
        auto paged_out = generator.generate_paged(prompt, gen_cfg);
        TORCH_CHECK(
            torch::equal(prealloc_out, paged_out),
            "end-to-end fused paged generation mismatch"
        );
    }

    // 3. 纯算子微基准：T_k = 512, T_q = 1, block_size = 16
    {
        minillm::PagedKVCacheConfig bcfg{1, 40, 2, 16, 4};
        minillm::PagedKVCache cache(bcfg);
        minillm::BlockAllocator alloc(bcfg.num_blocks);
        minillm::BlockTable table(&alloc, bcfg.block_size);
        TORCH_CHECK(table.append_tokens(512), "bench append failed");

        auto k = torch::randn({1, 2, 512, 4});
        auto v = torch::randn({1, 2, 512, 4});
        cache.write_kv(0, table, 0, k, v);
        auto q = torch::randn({1, 2, 1, 4});

        constexpr int kWarmup = 20;
        constexpr int kIters = 200;

        for (int i = 0; i < kWarmup; ++i) {
            (void)minillm::paged_attention(q, cache, 0, table);
            (void)minillm::paged_attention_fused(q, cache, 0, table);
        }

        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        for (int i = 0; i < kIters; ++i) {
            (void)minillm::paged_attention(q, cache, 0, table);
        }
        auto t1 = Clock::now();
        for (int i = 0; i < kIters; ++i) {
            (void)minillm::paged_attention_fused(q, cache, 0, table);
        }
        auto t2 = Clock::now();

        const double ref_us =
            std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
        const double fused_us =
            std::chrono::duration<double, std::micro>(t2 - t1).count() / kIters;

        std::cout << std::fixed << std::setprecision(2)
                  << "Microbench (T_k=512, T_q=1, B=16):\n"
                  << "  LibTorch PagedAttention: " << ref_us << " us/call\n"
                  << "  Fused C++ Kernel:        " << fused_us << " us/call\n"
                  << "  Kernel Speedup:          " << (ref_us / fused_us) << "x\n";
    }

    std::cout << "ALL LESSON 31 TESTS PASSED\n";
    return 0;
}