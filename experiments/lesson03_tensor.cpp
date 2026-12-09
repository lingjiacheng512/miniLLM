#include <torch/torch.h>
#include <iostream>
#include <cassert>

int main() {

    // 创建 [2, 3] 的 Float32 CPU Tensor
    auto x = torch::arange(
        1, 7,
        torch::dtype(torch::kFloat32)
            .device(torch::kCPU)
    ).reshape({2, 3});

    // 查看原始 Tensor
    std::cout << "x:\n" << x << "\n";

    // TODO 1：
    // 打印 x 的行数、列数
    // 打印 x 的 row stride、col stride
    std::cout << "row:" << x.size(0);
    std::cout << "col:" << x.size(1) << "\n";
    std::cout << "row stride:" << x.stride(0);
    std::cout << "col stride:" << x.stride(1) << "\n";
    // TODO 2：
    // 创建 y，将 x 的第 0 维和第 1 维交换
    torch::Tensor y;
    y = x.transpose(0,1);
    // TODO 3：
    // 创建 z，使 y 变为连续 Tensor
    torch::Tensor z;
    z = y.contiguous();
    // TODO 4：
    // 打印 y、z 的 Shape 和 Stride
    std::cout << "y_row:" << y.size(0);
    std::cout << "y_col:" << y.size(1) << "\n";
    std::cout << "y_row stride:" << y.stride(0);
    std::cout << "y_col stride:" << y.stride(1) << "\n";

    std::cout << "z_row:" << z.size(0);
    std::cout << "z_col:" << z.size(1) << "\n";
    std::cout << "z_row stride:" << z.stride(0);
    std::cout << "z_col stride:" << z.stride(1) << "\n";
    // TODO 5：
    // 使用 is_contiguous() 检查 x、y、z
    if(x.is_contiguous()){
        std::cout << "x is contiguous\n";
    } 
    if(y.is_contiguous()){
        std::cout << "y is contiguous\n";
    }
    if(z.is_contiguous()){
        std::cout << "z is contiguous\n";
    }
    return 0;
}
