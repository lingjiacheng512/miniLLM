#include <cassert>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "minillm/block_allocator.h"

int main() {
    // 1. 构造校验与初始状态
    bool caught_zero = false;
    try {
        minillm::BlockAllocator bad(0);
    } catch (const std::invalid_argument&) {
        caught_zero = true;
    }
    assert(caught_zero);

    minillm::BlockAllocator allocator(4);
    assert(allocator.num_blocks() == 4);
    assert(allocator.free_block_count() == 4);
    assert(allocator.used_block_count() == 0);

    // 2. 顺序分配与池满返回 nullopt
    auto b0 = allocator.allocate();
    auto b1 = allocator.allocate();
    assert(b0.has_value() && *b0 == 0);
    assert(b1.has_value() && *b1 == 1);
    assert(allocator.free_block_count() == 2);
    assert(allocator.used_block_count() == 2);
    assert(allocator.ref_count(0) == 1);
    assert(allocator.is_allocated(0));
    assert(!allocator.is_shared(0));

    // 3. 批量分配原子性
    auto empty_batch = allocator.allocate_batch(0);
    assert(empty_batch.has_value() && empty_batch->empty());
    assert(allocator.free_block_count() == 2);

    auto failed_batch = allocator.allocate_batch(3);
    assert(!failed_batch.has_value());
    assert(allocator.free_block_count() == 2);

    auto ok_batch = allocator.allocate_batch(2);
    assert(ok_batch.has_value() && ok_batch->size() == 2);
    assert(allocator.free_block_count() == 0);
    auto none = allocator.allocate();
    assert(!none.has_value());

    // 4. 引用计数、共享状态与归零回收
    allocator.retain(0);
    assert(allocator.ref_count(0) == 2);
    assert(allocator.is_shared(0));

    allocator.release(0);
    assert(allocator.ref_count(0) == 1);
    assert(!allocator.is_shared(0));
    assert(allocator.free_block_count() == 0);

    allocator.release(0);
    assert(allocator.ref_count(0) == 0);
    assert(!allocator.is_allocated(0));
    assert(allocator.free_block_count() == 1);

    // 5. 越界、Double Free 与非法 retain 拦截
    bool caught_double_free = false;
    try {
        allocator.release(0);
    } catch (const std::logic_error&) {
        caught_double_free = true;
    }
    assert(caught_double_free);

    bool caught_bad_retain = false;
    try {
        allocator.retain(0);
    } catch (const std::logic_error&) {
        caught_bad_retain = true;
    }
    assert(caught_bad_retain);

    bool caught_oob = false;
    try {
        (void)allocator.ref_count(4);
    } catch (const std::out_of_range&) {
        caught_oob = true;
    }
    assert(caught_oob);

    allocator.release(*b1);
    for (std::int64_t id : *ok_batch) {
        allocator.release(id);
    }
    assert(allocator.free_block_count() == 4);

    // 6. 共享 RAII BlockHandle（拷贝、自赋值、移动与作用域回收）
    {
        minillm::BlockHandle h1 = allocator.allocate_handle();
        assert(h1.valid());
        const std::int64_t id = h1.block_id();
        assert(allocator.ref_count(id) == 1);

        minillm::BlockHandle h2 = h1;
        assert(h2.valid() && h2.block_id() == id);
        assert(allocator.ref_count(id) == 2);
        assert(allocator.is_shared(id));

        minillm::BlockHandle h3 = std::move(h2);
        assert(!h2.valid());
        assert(h3.valid() && h3.block_id() == id);
        assert(allocator.ref_count(id) == 2);

        minillm::BlockHandle h4 = allocator.allocate_handle();
        const std::int64_t old_id = h4.block_id();
        assert(allocator.used_block_count() == 2);

        h4 = h1;
        assert(!allocator.is_allocated(old_id));
        assert(allocator.ref_count(id) == 3);

        h4 = h4;
        assert(allocator.ref_count(id) == 3);

        minillm::BlockHandle h5 = allocator.allocate_handle();
        const std::int64_t temp_id = h5.block_id();
        h5 = std::move(h3);
        assert(!h3.valid());
        assert(!allocator.is_allocated(temp_id));
        assert(allocator.ref_count(id) == 3);

        h1.reset();
        h1.reset();
        assert(allocator.ref_count(id) == 2);
    }

    assert(allocator.free_block_count() == 4);
    assert(allocator.used_block_count() == 0);

    std::cout << "ALL LESSON 27 TESTS PASSED\n";
    return 0;
}