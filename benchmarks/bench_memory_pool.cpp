#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <new>
#include <vector>

#include "minillm/memory_pool.h"

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    if (n % 2 == 0) {
        return (values[n / 2 - 1] + values[n / 2]) / 2.0;
    }
    return values[n / 2];
}

struct BenchCase {
    const char* name;
    std::size_t block_size;
    std::size_t num_blocks;
    std::size_t rounds;
};

// 模拟推理时的批量驻留与交替释放：先全部分配，再反复释放一半并重新申请
double bench_heap(
    const BenchCase& c,
    std::size_t alignment,
    std::uint64_t& sink
) {
    std::vector<void*> ptrs(c.num_blocks, nullptr);
    const std::align_val_t align_val{alignment};

    const auto start = Clock::now();

    for (std::size_t i = 0; i < c.num_blocks; ++i) {
        ptrs[i] = ::operator new(c.block_size, align_val);
        auto* bytes = static_cast<std::uint8_t*>(ptrs[i]);
        bytes[0] = static_cast<std::uint8_t>(i);
        sink += bytes[0];
    }

    for (std::size_t r = 0; r < c.rounds; ++r) {
        const std::size_t parity = r & 1;
        for (std::size_t i = parity; i < c.num_blocks; i += 2) {
            ::operator delete(ptrs[i], align_val);
            ptrs[i] = nullptr;
        }
        for (std::size_t i = parity; i < c.num_blocks; i += 2) {
            ptrs[i] = ::operator new(c.block_size, align_val);
            auto* bytes = static_cast<std::uint8_t*>(ptrs[i]);
            bytes[0] = static_cast<std::uint8_t>(r + i);
            sink += bytes[0];
        }
    }

    for (void* p : ptrs) {
        ::operator delete(p, align_val);
    }

    return elapsed_ms(start, Clock::now());
}

double bench_pool_raw(
    minillm::MemoryPool& pool,
    const BenchCase& c,
    std::uint64_t& sink
) {
    std::vector<void*> ptrs(c.num_blocks, nullptr);

    const auto start = Clock::now();

    for (std::size_t i = 0; i < c.num_blocks; ++i) {
        ptrs[i] = pool.allocate();
        auto* bytes = static_cast<std::uint8_t*>(ptrs[i]);
        bytes[0] = static_cast<std::uint8_t>(i);
        sink += bytes[0];
    }

    for (std::size_t r = 0; r < c.rounds; ++r) {
        const std::size_t parity = r & 1;
        for (std::size_t i = parity; i < c.num_blocks; i += 2) {
            pool.deallocate(ptrs[i]);
            ptrs[i] = nullptr;
        }
        for (std::size_t i = parity; i < c.num_blocks; i += 2) {
            ptrs[i] = pool.allocate();
            auto* bytes = static_cast<std::uint8_t*>(ptrs[i]);
            bytes[0] = static_cast<std::uint8_t>(r + i);
            sink += bytes[0];
        }
    }

    for (void* p : ptrs) {
        pool.deallocate(p);
    }

    return elapsed_ms(start, Clock::now());
}

double bench_pool_raii(
    minillm::MemoryPool& pool,
    const BenchCase& c,
    std::uint64_t& sink
) {
    std::vector<minillm::MemoryBlock> blocks;
    blocks.reserve(c.num_blocks);

    const auto start = Clock::now();

    for (std::size_t i = 0; i < c.num_blocks; ++i) {
        blocks.push_back(pool.allocate_block());
        auto* bytes = static_cast<std::uint8_t*>(blocks.back().data());
        bytes[0] = static_cast<std::uint8_t>(i);
        sink += bytes[0];
    }

    for (std::size_t r = 0; r < c.rounds; ++r) {
        const std::size_t parity = r & 1;
        for (std::size_t i = parity; i < c.num_blocks; i += 2) {
            blocks[i].reset();
        }
        for (std::size_t i = parity; i < c.num_blocks; i += 2) {
            blocks[i] = pool.allocate_block();
            auto* bytes = static_cast<std::uint8_t*>(blocks[i].data());
            bytes[0] = static_cast<std::uint8_t>(r + i);
            sink += bytes[0];
        }
    }

    blocks.clear();

    return elapsed_ms(start, Clock::now());
}

} // namespace

int main() {
    constexpr std::size_t kAlignment = 64;
    constexpr int kWarmupRuns = 2;
    constexpr int kMeasureRuns = 7;

    const std::vector<BenchCase> cases = {
        {"Tiny KV Block (512 B)", 512, 1024, 200},
        {"Page Size (4 KiB)", 4096, 1024, 200},
        {"LLM KV Block (32 KiB)", 32768, 512, 100},
    };

    std::uint64_t sink = 0;
    std::cout << std::fixed << std::setprecision(3);

    for (const auto& c : cases) {
        minillm::MemoryPool pool(c.block_size, c.num_blocks, kAlignment);

        for (int i = 0; i < kWarmupRuns; ++i) {
            bench_heap(c, kAlignment, sink);
            bench_pool_raw(pool, c, sink);
            bench_pool_raii(pool, c, sink);
        }

        std::vector<double> heap_ms;
        std::vector<double> raw_ms;
        std::vector<double> raii_ms;

        for (int i = 0; i < kMeasureRuns; ++i) {
            heap_ms.push_back(bench_heap(c, kAlignment, sink));
            raw_ms.push_back(bench_pool_raw(pool, c, sink));
            raii_ms.push_back(bench_pool_raii(pool, c, sink));
        }

        const double heap_med = median(heap_ms);
        const double raw_med = median(raw_ms);
        const double raii_med = median(raii_ms);
        const std::size_t total_ops = c.num_blocks + c.rounds * (c.num_blocks / 2);

        std::cout << "\n=== " << c.name
                  << " | blocks=" << c.num_blocks
                  << " | alloc+free ops=" << total_ops << " ===\n";
        std::cout << "  Heap (64B aligned): " << heap_med << " ms\n";
        std::cout << "  MemoryPool (raw):   " << raw_med << " ms"
                  << " (" << (heap_med / raw_med) << "x)\n";
        std::cout << "  MemoryPool (RAII):  " << raii_med << " ms"
                  << " (" << (heap_med / raii_med) << "x)\n";
    }

    std::cout << "\nchecksum=" << sink << "\n";
    return 0;
}