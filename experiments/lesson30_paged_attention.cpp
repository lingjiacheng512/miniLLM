#include <cmath>
#include <cstdint>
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

    // 1. 分块因果掩码与手算 Online Softmax 验证
    {
        auto m0 = minillm::make_block_causal_mask(0, 3, 0, 2);
        auto exp0 = torch::tensor(
            {{false, true}, {false, false}, {false, false}},
            torch::TensorOptions().dtype(torch::kBool)
        );
        TORCH_CHECK(torch::equal(m0, exp0), "block0 mask mismatch");

        auto m1 = minillm::make_block_causal_mask(0, 3, 2, 1);
        auto exp1 = torch::tensor(
            {{true}, {true}, {false}},
            torch::TensorOptions().dtype(torch::kBool)
        );
        TORCH_CHECK(torch::equal(m1, exp1), "block1 mask mismatch");

        minillm::PagedKVCacheConfig hand_cfg{1, 4, 1, 2, 1};
        minillm::PagedKVCache hand_cache(hand_cfg);
        minillm::BlockAllocator hand_alloc(4);
        minillm::BlockTable hand_table(&hand_alloc, 2);
        TORCH_CHECK(hand_table.append_tokens(3), "hand append failed");

        auto k = torch::tensor({{{{0.0f}, {2.0f}, {4.0f}}}});
        auto v = torch::tensor({{{{10.0f}, {20.0f}, {30.0f}}}});
        hand_cache.write_kv(0, hand_table, 0, k, v);

        auto q = torch::tensor({{{{1.0f}}}});
        auto out = minillm::paged_attention(q, hand_cache, 0, hand_table);
        auto expected = torch::tensor({{{{28.509371f}}}});
        check_close(out, expected, 1e-4, "hand online softmax");
    }

    // 2. 打乱物理块 [5, 2, 7]：Decode / Chunked Prefill / Full Prefill 算子对齐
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

        minillm::BlockTable table_a(&allocator, cfg.block_size);
        TORCH_CHECK(table_a.append_tokens(9), "append table_a failed");
        TORCH_CHECK(
            table_a.physical_block_ids() == std::vector<std::int64_t>({5, 2, 7}),
            "expected scrambled blocks [5, 2, 7]"
        );
        hold.clear();

        torch::manual_seed(2026);
        auto k_l1 = torch::randn({1, 2, 9, 4});
        auto v_l1 = torch::randn({1, 2, 9, 4});
        paged_cache.write_kv(1, table_a, 0, k_l1, v_l1);

        auto gk = paged_cache.gather_key(1, table_a);
        auto gv = paged_cache.gather_value(1, table_a);

        for (std::int64_t tq : {1, 3, 9}) {
            auto q = torch::randn({1, 2, tq, 4});
            auto actual = minillm::paged_attention(q, paged_cache, 1, table_a);
            auto ref = minillm::causal_attention_with_past(q, gk, gv);
            check_close(actual, ref, 1e-5, "scrambled paged_attention");
        }

        auto q_big = torch::randn({1, 2, 2, 4}) * 50.0f;
        check_close(
            minillm::paged_attention(q_big, paged_cache, 1, table_a),
            minillm::causal_attention_with_past(q_big, gk, gv),
            1e-4,
            "large score stability"
        );
    }

    // 3. 端到端整网验证：CausalLM::forward_paged 与 Generator::generate_paged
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

        auto ids = torch::tensor({{1, 3, 5, 7, 9, 2, 4}}, torch::kInt64);
        auto expected_logits = model.forward(ids);

        // 使用 block_size = 3 故意触发跨块 Prefill (4) + 跨块 Decode (1, 1, 1)
        minillm::PagedKVCacheConfig pcfg;
        pcfg.num_layers = cfg.num_layers;
        pcfg.num_blocks = 8;
        pcfg.num_heads = cfg.num_heads;
        pcfg.block_size = 3;
        pcfg.head_dim = cfg.hidden_size / cfg.num_heads;

        minillm::PagedKVCache paged_cache(pcfg);
        minillm::BlockAllocator allocator(pcfg.num_blocks);
        minillm::BlockTable table(&allocator, pcfg.block_size);

        std::vector<torch::Tensor> parts;
        parts.push_back(
            model.forward_paged(ids.narrow(1, 0, 4), paged_cache, table)
        );
        for (std::int64_t i = 4; i < ids.size(1); ++i) {
            parts.push_back(
                model.forward_paged(ids.narrow(1, i, 1), paged_cache, table)
            );
        }
        auto paged_logits = torch::cat(parts, 1);
        check_close(paged_logits, expected_logits, 1e-5, "end-to-end forward_paged");
        TORCH_CHECK(table.num_tokens() == ids.size(1), "table num_tokens mismatch");

        // 自回归生成三路径完全一致：Naive == Preallocated == Paged
        minillm::Generator generator(model);
        minillm::GenerationConfig gen_cfg;
        gen_cfg.max_new_tokens = 12;
        gen_cfg.eos_token_id = std::nullopt;
        gen_cfg.sampling.mode = minillm::SamplingMode::Greedy;
        gen_cfg.paged_block_size = 4;

        auto naive_out = generator.generate(ids, gen_cfg);

        gen_cfg.preallocate_kv_cache = true;
        auto prealloc_out = generator.generate_cached(ids, gen_cfg);

        minillm::GenerationStats paged_stats;
        auto paged_out = generator.generate_paged(ids, gen_cfg, &paged_stats);

        TORCH_CHECK(
            torch::equal(naive_out, prealloc_out),
            "naive vs prealloc mismatch"
        );
        TORCH_CHECK(
            torch::equal(prealloc_out, paged_out),
            "prealloc vs paged generation mismatch"
        );
        TORCH_CHECK(
            paged_stats.generated_tokens == gen_cfg.max_new_tokens,
            "paged_stats generated_tokens mismatch"
        );
        TORCH_CHECK(
            paged_stats.ttft_ms.has_value() && paged_stats.tpot_ms.has_value(),
            "paged_stats missing ttft/tpot"
        );
    }

    std::cout << "ALL LESSON 30 END-TO-END TESTS PASSED\n";
    return 0;
}