#include "MatrixView2D.h"

#include <cassert>
#include <vector>

int main() {
    std::vector<float> data = {
        1, 2, 3,
        4, 5, 6
    };

    MatrixView2D a(data, 2, 3, 3, 1);

    assert(a.at(0, 0) == 1);
    assert(a.at(1, 2) == 6);

    // 创建转置 View
    MatrixView2D b = a.transpose();

    assert(b.rows() == 3);
    assert(b.cols() == 2);

    assert(b.at(0, 0) == 1);
    assert(b.at(0, 1) == 4);
    assert(b.at(1, 0) == 2);
    assert(b.at(2, 1) == 6);

    // 验证共享 Storage
    b.at(0, 1) = 100;

    assert(a.at(1, 0) == 100);
    assert(data[3] == 100);

    return 0;
}