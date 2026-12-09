#include "MatrixView2D.h"

#include <stdexcept>

// TODO 1：按照 Stride 访问数据
float& MatrixView2D::at(
    std::size_t row,
    std::size_t col
){
    // 1. 检查 row 和 col 是否越界

    // 2. 计算 offset
    // offset = row * rowStride_
    //        + col * colStride_

    // 3. 通过 storage_ 返回元素引用
    if(row>=rows_||col>=cols_){
        throw std::out_of_range("越界");
    }
    std::size_t offset = row * rowStride_ + col * colStride_;
    return storage_[offset];
}

// TODO 2：生成转置 View
MatrixView2D MatrixView2D::transpose() {
    // 返回新的 MatrixView2D
    //
    // 需要交换：
    // rows_       <-> cols_
    // rowStride_  <-> colStride_
    //
    // 注意：新 View 应当引用相同的 storage_
    return MatrixView2D(
        storage_,
        cols_,
        rows_,
        colStride_,
        rowStride_
    );
}