
#include <torch/torch.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <numeric>
#include <vector>
#include <iostream>
#include <iomanip>
#include <utility>

#include "minillm/generator.h"
#include "minillm/weight_loader.h"

// 在此处放置：
// BenchmarkResult
// mean()
// median()
// run_benchmark()

struct BenchmarkResult {
    double total_ms = 0.0;
    double ttft_ms = 0.0;
    double tpot_ms = 0.0;
    double tokens_per_second = 0.0;
};

double mean(const std::vector<double>& values) {
    TORCH_CHECK(!values.empty());

    return std::accumulate(
        values.begin(),
        values.end(),
        0.0
    ) / values.size();
}

double median(std::vector<double> values) {
    TORCH_CHECK(!values.empty());

    std::sort(values.begin(), values.end());

    auto n = values.size();

    if (n % 2 == 0) {
        return (values[n / 2 - 1] +
                values[n / 2]) / 2.0;
    }

    return values[n / 2];
}


BenchmarkResult run_benchmark(
    const minillm::Generator& generator,
    const torch::Tensor& prompt,
    const minillm::GenerationConfig& config,
    bool use_cache,
    int warmup_runs = 3,
    int measure_runs = 5
) {
    TORCH_CHECK(warmup_runs >= 0);
    TORCH_CHECK(measure_runs > 0);
    TORCH_CHECK(config.max_new_tokens >= 2);
    TORCH_CHECK(!config.eos_token_id.has_value());

    auto run_once = [&](minillm::GenerationStats* stats) {
        if (use_cache) {
            return generator.generate_cached(
                prompt, config, stats
            );
        }

        return generator.generate(
            prompt, config, stats
        );
    };

    // TODO 8:
    // 执行 warmup_runs 次预热
    // 调用 run_once(nullptr)
    for(int i = 0;i<warmup_runs ;i++){
        run_once(nullptr);
    }

    std::vector<double> total_times;
    std::vector<double> ttft_times;
    std::vector<double> tpot_times;
    std::vector<double> throughputs;

    for (int i = 0; i < measure_runs; ++i) {

        minillm::GenerationStats stats;

        run_once(&stats);

        TORCH_CHECK(
            stats.generated_tokens == config.max_new_tokens,
            "generated_tokens mismatch"
        );

        TORCH_CHECK(
            stats.ttft_ms.has_value(),
            "ttft_ms not set"
        );
        TORCH_CHECK(
            stats.tpot_ms.has_value(),
            "tpot_ms not set"
        );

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


int main() {
    torch::NoGradGuard no_grad;

    // 固定 LibTorch CPU 算子内部线程数
    at::set_num_threads(1);

    auto loaded = minillm::load_weights(
        "../../weights/tiny_model"
    );

    auto params =
        minillm::build_model_params(loaded);

    minillm::CausalLM model(
        loaded.config,
        params
    );

    minillm::Generator generator(model);

    std::vector<std::pair<int, int>> cases = {
        {16, 16},
        {16, 64},
        {64, 16},
        {64, 64},
        {128, 64},
        {256, 64},
        {256, 128},
        {512, 128}
    };

    std::cout << std::fixed
              << std::setprecision(3);

    std::cout << "CPU threads: "
              << at::get_num_threads()
              << "\n";

    for (auto [prompt_len, gen_len] : cases) {

        auto prompt = torch::arange(
            prompt_len,
            torch::kInt64
        ).remainder(
            model.vocab_size()
        ).reshape({1, prompt_len});

        minillm::GenerationConfig config;

        config.max_new_tokens = gen_len;
        config.eos_token_id = std::nullopt;

        config.sampling.mode =
            minillm::SamplingMode::Greedy;

        // 1) 无缓存
        config.preallocate_kv_cache = false;
        auto naive = run_benchmark(
            generator, prompt, config, false
        );

        // 2) 动态缓存
        config.preallocate_kv_cache = false;
        auto dynamic = run_benchmark(
            generator, prompt, config, true
        );

        // 3) 预分配缓存
        config.preallocate_kv_cache = true;
        auto preallocated = run_benchmark(
            generator, prompt, config, true
        );

        double overall_speedup =
            naive.total_ms / preallocated.total_ms;

        double cache_speedup =
            dynamic.total_ms / preallocated.total_ms;

        std::cout
            << "\n=== Prompt: " << prompt_len
            << " | Generate: " << gen_len
            << " ===\n";

        std::cout << "Naive:\n"
                  << "  Total: " << naive.total_ms << " ms\n"
                  << "  TTFT:  " << naive.ttft_ms << " ms\n"
                  << "  TPOT:  " << naive.tpot_ms << " ms\n"
                  << "  TPS:   " << naive.tokens_per_second
                  << "\n";

        std::cout << "Dynamic:\n"
                  << "  Total: " << dynamic.total_ms << " ms\n"
                  << "  TTFT:  " << dynamic.ttft_ms << " ms\n"
                  << "  TPOT:  " << dynamic.tpot_ms << " ms\n"
                  << "  TPS:   " << dynamic.tokens_per_second
                  << "\n";

        std::cout << "Preallocated:\n"
                  << "  Total: " << preallocated.total_ms << " ms\n"
                  << "  TTFT:  " << preallocated.ttft_ms << " ms\n"
                  << "  TPOT:  " << preallocated.tpot_ms << " ms\n"
                  << "  TPS:   " << preallocated.tokens_per_second
                  << "\n";

        std::cout << "Overall speedup (naive / preallocated): "
                  << overall_speedup << "x\n";
        std::cout << "Cache speedup (dynamic / preallocated): "
                  << cache_speedup << "x\n";
    }

    return 0;
}
