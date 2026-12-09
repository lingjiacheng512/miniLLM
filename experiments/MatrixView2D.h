#pragma once

#include <cstddef>
#include <vector>

class MatrixView2D {
public:
    MatrixView2D(
        std::vector<float>& storage,
        std::size_t rows,
        std::size_t cols,
        std::size_t rowStride,
        std::size_t colStride
    )
        : storage_(storage),
          rows_(rows),
          cols_(cols),
          rowStride_(rowStride),
          colStride_(colStride)
    {}

    float& at(
        std::size_t row,
        std::size_t col
    );

    MatrixView2D transpose();

    std::size_t rows() const noexcept {
        return rows_;
    }

    std::size_t cols() const noexcept {
        return cols_;
    }

private:
    std::vector<float>& storage_;

    std::size_t rows_;
    std::size_t cols_;

    std::size_t rowStride_;
    std::size_t colStride_;
};