
#include "Matrix2D.h"

#include <stdexcept>

// TODO 1：构造函数
Matrix2D::Matrix2D(
    std::size_t rows,
    std::size_t cols
) {
    // 保存 rows 和 cols
    // 为 data_ 分配 rows * cols 个元素
    // 初始化全部元素为 0
    // 行数或列数为 0 时抛出 invalid_argument
    if(rows == 0 || cols == 0){
        throw std::runtime_error("invalid_argument");
    }
    rows_ = rows;
    cols_ = cols;
    data_ = std::vector<float>(rows_*cols_,0);
}

// TODO 2：可修改访问
float& Matrix2D::at(
    std::size_t row,
    std::size_t col
) {
    // 检查 row、col 是否越界
    // 使用 row * cols_ + col 计算 offset
    // 返回对应元素的引用
    if(row>=rows_||col>=cols_){
        throw std::out_of_range("越界");
    }
    std::size_t offset = row * cols_ + col;
    return data_[offset];

    throw std::logic_error("TODO");
}

// TODO 3：只读访问
const float& Matrix2D::at(
    std::size_t row,
    std::size_t col
) const {
    // 同样检查越界
    // 返回对应元素的 const 引用
    if(row>=rows_||col>=cols_){
        throw std::runtime_error("invalid_argument");
    }
    std::size_t offset = row * cols_ + col;

    return data_[offset];
    throw std::logic_error("TODO");
}
