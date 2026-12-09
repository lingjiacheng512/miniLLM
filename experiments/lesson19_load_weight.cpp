
#include <torch/torch.h>
#include <iostream>
#include <filesystem>

#include "minillm/weight_loader.h"
#include "minillm/causal_lm.h"

int main() {
    torch::NoGradGuard no_grad;

    // TODO 27:
    // 调用 load_weights()
    // 加载 weights/tiny_model   
    namespace fs = std::filesystem;
    // exe 在 build/Release 或 build → 找仓库根的 weights
    fs::path dir = fs::current_path();
    while (!fs::exists(
        dir / "weights" / "tiny_model" / "manifest.txt"
    )) {
        auto parent = dir.parent_path();

        TORCH_CHECK(
            !parent.empty() && parent != dir,
            "failed to locate model directory"
        );

        dir = parent;
    }
    auto weights = minillm::load_weights(dir / "weights" / "tiny_model");
    // TODO 28:
    // 调用 build_model_params()
    // 构建 CausalLMParams
    auto params = minillm::build_model_params(weights);
    // TODO 29:
    // 使用加载的 config 和 params
    // 构造 CausalLM
    minillm::CausalLM model(weights.config,params);
    auto token_ids = torch::tensor(
        {
            {1, 3, 5, 7, 9},
            {2, 4, 6, 8, 10}
        },
        torch::TensorOptions()
            .dtype(torch::kInt64)
    );

    // TODO 30:
    // 执行完整 forward()
    // 得到 [2,5,16]
    auto cpp_output = model.forward(token_ids);
    // TODO 31:
    // 从 TensorMap 取得 Python 参考输出
    // reference.logits
    auto py_output = weights.tensors.at("reference.logits");
    // TODO 32:
    // 检查 Shape 完全一致
    // 检查 CPU Float32
    // 检查有限值
    TORCH_CHECK(cpp_output.sizes().equals(py_output.sizes()),
                "shape mismatch: cpp ", cpp_output.sizes(),
                " vs py ", py_output.sizes());
    TORCH_CHECK(cpp_output.device().is_cpu() && py_output.device().is_cpu(),
                "tensors must be on CPU");
    TORCH_CHECK(cpp_output.scalar_type() == torch::kFloat32 &&
                py_output.scalar_type() == torch::kFloat32,
                "tensors must be float32");
    TORCH_CHECK(cpp_output.isfinite().all().item<bool>(),
                "cpp_output contains non-finite values");
    TORCH_CHECK(py_output.isfinite().all().item<bool>(),
                "py_output contains non-finite values");

    // TODO 33:
    // 计算最大绝对误差
    // 计算平均绝对误差
    auto diff = (cpp_output - py_output).abs();
    auto max_err = diff.max().item<float>();
    auto mean_err = diff.mean().item<float>();

    // TODO 34:
    // 使用 TORCH_CHECK
    // 验证最大误差 < 1e-5
    TORCH_CHECK(max_err < 1e-5,
                "max abs error too large: ", max_err);

    // TODO 35:
    // 执行 forward_last()
    // 与 reference.last_logits 比较
    // 检查 Shape 和数值
    auto cpp_last = model.forward_last(token_ids);
    auto py_last = weights.tensors.at("reference.last_logits");
    TORCH_CHECK(cpp_last.sizes().equals(py_last.sizes()),
                "last shape mismatch: cpp ", cpp_last.sizes(),
                " vs py ", py_last.sizes());
    auto last_diff = (cpp_last - py_last).abs();
    auto last_max_err = last_diff.max().item<float>();
    TORCH_CHECK(last_max_err < 1e-5,
                "last max abs error too large: ", last_max_err);

    // TODO 36:
    // 比较 Python 和 C++ 的 argmax
    auto cpp_argmax = cpp_output.argmax(-1);
    auto py_argmax = py_output.argmax(-1);
    auto argmax_match = cpp_argmax.eq(py_argmax).all().item<bool>();
    TORCH_CHECK(argmax_match,
                "argmax mismatch between cpp and py");

    // TODO 37:
    // 打印所有结果
    std::cout << "=== forward comparison ===\n";
    std::cout << "cpp_output shape: " << cpp_output.sizes() << "\n";
    std::cout << "py_output shape:  " << py_output.sizes() << "\n";
    std::cout << "max abs error:  " << max_err << "\n";
    std::cout << "mean abs error: " << mean_err << "\n";
    std::cout << "\n=== forward_last comparison ===\n";
    std::cout << "cpp_last shape: " << cpp_last.sizes() << "\n";
    std::cout << "py_last shape:  " << py_last.sizes() << "\n";
    std::cout << "last max abs error: " << last_max_err << "\n";
    std::cout << "\n=== argmax comparison ===\n";
    std::cout << "cpp argmax:\n" << cpp_argmax << "\n";
    std::cout << "py argmax:\n"  << py_argmax << "\n";
    std::cout << "argmax match: " << (argmax_match ? "true" : "false") << "\n";
    std::cout << "\nALL CHECKS PASSED\n";

    return 0;
}
