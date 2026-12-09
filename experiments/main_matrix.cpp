#include "Matrix2D.h"

#include <cassert>
#include <stdexcept>

int main() {
    Matrix2D a(2, 3);
    assert(a.rows() == 2 && a.cols() == 3);
    assert(a.at(0, 1) == 0.0f);
    a.at(0, 0) = 10.0f;
    a.at(1, 2) = 60.0f;
    const Matrix2D& ref = a;
    assert(ref.at(0, 0) == 10.0f);

    bool caught = false;
    try {
        a.at(2, 0);
    } catch (const std::out_of_range&) {
        caught = true;
    }
    assert(caught);

    Matrix2D b = a;
    b.at(1, 2) = 99.0f;
    assert(a.at(1, 2) == 60.0f);
    assert(b.at(1, 2) == 99.0f);
}
