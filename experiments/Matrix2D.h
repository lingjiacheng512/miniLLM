
#pragma once

#include <cstddef>
#include <vector>

class Matrix2D {
public:
    // 创建 rows 行、cols 列的矩阵
    Matrix2D(std::size_t rows, std::size_t cols);

    // 可修改访问
    float& at(std::size_t row, std::size_t col);

    // 只读访问
    const float& at(
        std::size_t row,
        std::size_t col
    ) const;

    // 获取矩阵尺寸
    std::size_t rows() const noexcept {
        return rows_;
    }

    std::size_t cols() const noexcept {
        return cols_;
    }

private:
    std::size_t rows_;
    std::size_t cols_;

    std::vector<float> data_;
};
