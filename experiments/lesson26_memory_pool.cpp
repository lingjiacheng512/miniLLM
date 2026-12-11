#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "minillm/memory_pool.h"

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::cerr << "CHECK FAILED at line " << __LINE__            \
                      << ": " #cond << "\n";                            \
            return 1;                                                   \
        }                                                               \
    } while (0)

int main() {
    // 1. 对齐与容量计算
    minillm::MemoryPool pool(100, 4, 64);

    CHECK(pool.block_size() == 128);
    CHECK(pool.num_blocks() == 4);
    CHECK(pool.free_blocks() == 4);
    CHECK(pool.used_blocks() == 0);
    CHECK(pool.total_bytes() == 512);
    CHECK(pool.alignment() == 64);

    // 2. 连续分配、64B 对齐与可读写性
    std::vector<void*> ptrs;
    for (int i = 0; i < 4; ++i) {
        void* p = pool.allocate();
        CHECK(p != nullptr);
        CHECK(reinterpret_cast<std::uintptr_t>(p) % 64 == 0);
        std::memset(p, i + 1, pool.block_size());
        ptrs.push_back(p);
    }

    CHECK(pool.free_blocks() == 0);
    CHECK(pool.used_blocks() == 4);
    CHECK(pool.allocate() == nullptr);

    // 3. 释放与 LIFO 复用
    void* freed_ptr = ptrs[2];
    pool.deallocate(freed_ptr);
    CHECK(pool.free_blocks() == 1);

    void* reused_ptr = pool.allocate();
    CHECK(reused_ptr == freed_ptr);
    CHECK(pool.free_blocks() == 0);

    // 4. 空指针、越界指针、非对齐指针与 Double Free 防护
    pool.deallocate(nullptr);

    bool caught_oob = false;
    int stack_var = 42;
    try {
        pool.deallocate(&stack_var);
    } catch (const std::invalid_argument&) {
        caught_oob = true;
    }
    CHECK(caught_oob);

    bool caught_misaligned = false;
    try {
        auto* mid = static_cast<std::uint8_t*>(ptrs[0]) + 8;
        pool.deallocate(mid);
    } catch (const std::invalid_argument&) {
        caught_misaligned = true;
    }
    CHECK(caught_misaligned);

    pool.deallocate(ptrs[0]);
    bool caught_double_free = false;
    try {
        pool.deallocate(ptrs[0]);
    } catch (const std::logic_error&) {
        caught_double_free = true;
    }
    CHECK(caught_double_free);

    pool.deallocate(ptrs[1]);
    pool.deallocate(reused_ptr);
    pool.deallocate(ptrs[3]);
    CHECK(pool.free_blocks() == 4);

    // 5. RAII MemoryBlock、移动语义与作用域自动归还
    {
        minillm::MemoryBlock b1 = pool.allocate_block();
        CHECK(b1.valid());
        CHECK(static_cast<bool>(b1));
        CHECK(pool.used_blocks() == 1);

        void* raw_addr = b1.data();

        minillm::MemoryBlock b2 = std::move(b1);
        CHECK(!b1.valid());
        CHECK(b2.valid());
        CHECK(b2.data() == raw_addr);
        CHECK(pool.used_blocks() == 1);

        minillm::MemoryBlock b3 = pool.allocate_block();
        CHECK(pool.used_blocks() == 2);

        b3 = std::move(b2);
        CHECK(!b2.valid());
        CHECK(b3.data() == raw_addr);
        CHECK(pool.used_blocks() == 1);

        b3.reset();
        CHECK(!b3.valid());
        CHECK(pool.used_blocks() == 0);

        // 重复 reset 应当安全无操作
        b3.reset();
        CHECK(pool.used_blocks() == 0);
    }

    CHECK(pool.free_blocks() == 4);
    CHECK(pool.used_blocks() == 0);

    // 6. 非法构造参数检查
    bool caught_bad_align = false;
    try {
        minillm::MemoryPool bad_pool(64, 4, 48);
    } catch (const std::invalid_argument&) {
        caught_bad_align = true;
    }
    CHECK(caught_bad_align);

    std::cout << "ALL LESSON 26 TESTS PASSED\n";
    return 0;
}