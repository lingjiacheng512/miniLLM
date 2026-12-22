#include <algorithm>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <utility>
#include <vector>

#include "minillm/generator.h"
#include "minillm/weight_loader.h"

namespace {

enum class BenchMode {
    Naive,
    DynamicCache,
    PreallocatedCache,
    PagedCache
};

struct BenchmarkResult {
    double total_ms = 0.0;
    double ttft_ms = 0.0;
    double tpot_ms = 0.0;
    double tokens_per_second = 0.0;
};

double median(std::vector<double> values) {
    TORCH_CHECK(!values.empty());
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    if (n % 2 == 0) {
        return (values[n / 2 - 1] + values[n / 2]) / 2.0;
    }
    return values[n / 2];
}

BenchmarkResult run_benchmark(
    const minillm::Generator& generator,
    const torch::Tensor& prompt,
    const minillm::GenerationConfig& base_config,
    BenchMode mode,
    int warmup_runs = 3,
    int measure_runs = 5
) {
    TORCH_CHECK(warmup_runs >= 0 && measure_runs > 0);
    TORCH_CHECK(base_config.max_new_tokens >= 2);
    TORCH_CHECK(!base_config.eos_token_id.has_value());

    auto cfg = base_config;
    cfg.preallocate_kv_cache = (mode == BenchMode::PreallocatedCache);

    auto run_once = [&](minillm::GenerationStats* stats) {
        switch (mode) {
            case BenchMode::Naive:
                return generator.generate(prompt, cfg, stats);
            case BenchMode::DynamicCache:
            case BenchMode::PreallocatedCache:
                return generator.generate_cached(prompt, cfg, stats);
            case BenchMode::PagedCache:
                return generator.generate_paged(prompt, cfg, stats);
        }
        TORCH_CHECK(false, "unknown BenchMode");
    };

    for (int i = 0; i < warmup_runs; ++i) {
        (void)run_once(nullptr);
    }

    std::vector<double> total_times;
    std::vector<double> ttft_times;
    std::vector<double> tpot_times;
    std::vector<double> throughputs;

    for (int i = 0; i < measure_runs; ++i) {
        minillm::GenerationStats stats;
        (void)run_once(&stats);
        TORCH_CHECK(stats.generated_tokens == cfg.max_new_tokens);
        TORCH_CHECK(stats.ttft_ms.has_value() && stats.tpot_ms.has_value());
        total_times.push_back(stats.total_ms);
        ttft_times.push_back(*stats.ttft_ms);
        tpot_times.push_back(*stats.tpot_ms);
        throughputs.push_back(stats.tokens_per_second);
    }

    BenchmarkResult result;
    result.total_ms = median(total_times);
    result.ttft_ms = median(ttft_times);
    result.tpot_ms = median(tpot_times);
    result.tokens_per_second = median(throughputs);
    return result;
}

void print_row(const char* name, const BenchmarkResult& r) {
    std::cout << "  " << std::left << std::setw(14) << name
              << " Total: " << std::right << std::setw(8) << r.total_ms << " ms"
              << " | TTFT: " << std::setw(7) << r.ttft_ms << " ms"
              << " | TPOT: " << std::setw(6) << r.tpot_ms << " ms"
              << " | TPS: " << std::setw(8) << r.tokens_per_second << "\n";
}

} // namespace

int main() {
    torch::NoGradGuard no_grad;
    at::set_num_threads(1);

    auto loaded = minillm::load_weights("../../weights/tiny_model");
    auto params = minillm::build_model_params(loaded);
    minillm::CausalLM model(loaded.config, params);
    minillm::Generator generator(model);

    const std::vector<std::pair<int, int>> cases = {
        {16, 16},
        {64, 64},
        {128, 64},
        {256, 64},
        {512, 128}
    };

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "CPU threads: " << at::get_num_threads() << "\n";

    for (auto [prompt_len, gen_len] : cases) {
        auto prompt = torch::arange(prompt_len, torch::kInt64)
            .remainder(model.vocab_size())
            .reshape({1, prompt_len});

        minillm::GenerationConfig config;
        config.max_new_tokens = gen_len;
        config.eos_token_id = std::nullopt;
        config.sampling.mode = minillm::SamplingMode::Greedy;
        config.paged_block_size = 16;

        auto naive = run_benchmark(generator, prompt, config, BenchMode::Naive);
        auto dynamic = run_benchmark(generator, prompt, config, BenchMode::DynamicCache);
        auto prealloc = run_benchmark(generator, prompt, config, BenchMode::PreallocatedCache);
        auto paged = run_benchmark(generator, prompt, config, BenchMode::PagedCache);

        std::cout << "\n=== Prompt: " << prompt_len
                  << " | Generate: " << gen_len
                  << " | block_size: " << config.paged_block_size << " ===\n";
        print_row("Naive", naive);
        print_row("Dynamic", dynamic);
        print_row("Preallocated", prealloc);
        print_row("Paged", paged);
        std::cout << "  Speedup (Paged vs Naive):        "
                  << (naive.total_ms / paged.total_ms) << "x\n";
        std::cout << "  Ratio   (Paged vs Preallocated): "
                  << (paged.total_ms / prealloc.total_ms) << "x\n";
    }

    return 0;
}