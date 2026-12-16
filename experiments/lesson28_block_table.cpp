#include <cassert>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "minillm/block_allocator.h"
#include "minillm/block_table.h"

int main() {
    minillm::BlockAllocator allocator(6);

    // 1. 构造参数校验
    bool caught_null = false;
    try {
        minillm::BlockTable bad(nullptr, 4);
    } catch (const std::invalid_argument&) {
        caught_null = true;
    }
    assert(caught_null);

    bool caught_bad_size = false;
    try {
        minillm::BlockTable bad(&allocator, 0);
    } catch (const std::invalid_argument&) {
        caught_bad_size = true;
    }
    assert(caught_bad_size);

    // 2. 初始状态与按需分配
    minillm::BlockTable table(&allocator, 4);
    assert(table.empty());
    assert(table.block_size() == 4);
    assert(table.num_tokens() == 0);
    assert(table.num_blocks() == 0);
    assert(table.capacity_tokens() == 0);

    // 追加 0 个 Token：无操作
    assert(table.append_tokens(0));
    assert(table.num_blocks() == 0);

    // Prefill 5 个 Token -> 需要 2 个块 (Block 0, Block 1)
    assert(table.append_tokens(5));
    assert(table.num_tokens() == 5);
    assert(table.num_blocks() == 2);
    assert(table.capacity_tokens() == 8);
    assert(allocator.used_block_count() == 2);

    // Decode 3 个 Token -> 恰好填满第 2 块，不新申请块
    assert(table.append_tokens(3));
    assert(table.num_tokens() == 8);
    assert(table.num_blocks() == 2);
    assert(allocator.used_block_count() == 2);

    // 再 Decode 1 个 Token -> 触发申请第 3 个块 (Block 2)
    assert(table.append_tokens(1));
    assert(table.num_tokens() == 9);
    assert(table.num_blocks() == 3);
    assert(allocator.used_block_count() == 3);

    // 3. 地址翻译与 Slot 计算验证
    const auto ids = table.physical_block_ids();
    assert(ids.size() == 3);
    assert(ids[0] == 0 && ids[1] == 1 && ids[2] == 2);

    auto loc0 = table.locate(0);
    assert(loc0.logical_block == 0 && loc0.physical_block == 0 && loc0.block_offset == 0);
    assert(table.slot_id(0) == 0);

    auto loc5 = table.locate(5);
    assert(loc5.logical_block == 1 && loc5.physical_block == 1 && loc5.block_offset == 1);
    assert(table.slot_id(5) == 5);

    auto loc8 = table.locate(8);
    assert(loc8.logical_block == 2 && loc8.physical_block == 2 && loc8.block_offset == 0);
    assert(table.slot_id(8) == 8);

    // 越界访问拦截
    bool caught_pos_oob = false;
    try {
        (void)table.locate(9);
    } catch (const std::out_of_range&) {
        caught_pos_oob = true;
    }
    assert(caught_pos_oob);

    // 4. 物理块不足时的原子性失败（剩余 3 块，请求 16 个新 Token 需要 4 块）
    assert(!table.append_tokens(16));
    assert(table.num_tokens() == 9);
    assert(table.num_blocks() == 3);
    assert(allocator.free_block_count() == 3);

    // 5. fork() 共享前缀与 replace_block() 替换测试
    {
        minillm::BlockTable child = table.fork();
        assert(child.num_tokens() == 9);
        assert(child.physical_block_ids() == ids);
        assert(allocator.ref_count(0) == 2);
        assert(allocator.ref_count(1) == 2);
        assert(allocator.ref_count(2) == 2);
        assert(allocator.is_shared(2));

        // 模拟对 child 的第 2 号逻辑块执行 Copy-on-Write 替换
        minillm::BlockHandle fresh = allocator.allocate_handle();
        assert(fresh.valid());
        const std::int64_t fresh_id = fresh.block_id();

        child.replace_block(2, std::move(fresh));
        assert(child.physical_block_id(2) == fresh_id);
        assert(table.physical_block_id(2) == 2);
        assert(allocator.ref_count(2) == 1);
        assert(!allocator.is_shared(2));
        assert(allocator.ref_count(fresh_id) == 1);
    }

    // child 析构后，独享块 fresh_id 应自动归还，共享块引用计数降回 1
    assert(allocator.used_block_count() == 3);
    assert(allocator.ref_count(0) == 1);
    assert(allocator.ref_count(1) == 1);
    assert(allocator.ref_count(2) == 1);

    // 6. 移动语义与源对象不变量检查
    minillm::BlockTable moved = std::move(table);
    assert(table.empty());
    assert(table.num_blocks() == 0);
    assert(moved.num_tokens() == 9);
    assert(moved.num_blocks() == 3);
    assert(allocator.used_block_count() == 3);

    moved.clear();
    assert(moved.empty());
    assert(moved.num_blocks() == 0);
    assert(allocator.free_block_count() == 6);

    std::cout << "ALL LESSON 28 TESTS PASSED\n";
    return 0;
}