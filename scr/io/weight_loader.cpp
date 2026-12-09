
#include "minillm/weight_loader.h"

#include <fstream>
#include <limits>
#include <stdexcept>
#include <algorithm>


namespace minillm {

torch::Tensor load_f32_tensor(
    const std::filesystem::path& path,
    const std::vector<std::int64_t>& shape
) {
    // TODO 5:
    // 检查 shape 不为空
    // 检查每一个维度都大于 0
    bool allPositive = std::all_of(shape.begin(), shape.end(),
                                   [](auto x) { return x > 0; });
    TORCH_CHECK(!shape.empty() && allPositive,
                "shape are empty or shape not all positive");
    // TODO 6:
    // 计算 Tensor 的 numel
    // 注意乘法溢出
    // 本节可限制最多 100 万个元素
    int64_t numel = 1;
    for(auto x : shape){
        TORCH_CHECK(numel <= (1000000 / x),
                "numel exceeds 1000000");
        numel *= x;
    }
    
    // TODO 7:
    // 计算 expected_bytes
    // numel * sizeof(float)
    auto expected_bytes = numel * sizeof(float);
    // TODO 8:
    // 使用 std::filesystem::file_size()
    // 验证文件字节数完全匹配
    auto actual_bytes = std::filesystem::file_size(path);
    TORCH_CHECK(expected_bytes == actual_bytes,
                "expected_bytes != actual_bytes");
    // TODO 9:
    // 使用 std::ifstream
    // 以 binary 模式打开文件
    // 检查打开是否成功
    std::ifstream file(path, std::ios::binary);
    TORCH_CHECK(file.is_open(),
                "failed to open file: ", path.string());
    // TODO 10:
    // 创建 std::vector<float> buffer
    // 读取二进制数据
    // 检查实际读取的字节数量

    std::vector<float> buffer(numel);
    const auto bytes =
    static_cast<std::streamsize>(expected_bytes);

    file.read(
        reinterpret_cast<char*>(buffer.data()),
        bytes
    );

    TORCH_CHECK(
        file && file.gcount() == bytes,
        "failed to read complete tensor: ",
        path.string()
    );
    // TODO 11:
    // 使用 torch::from_blob()
    // 将 buffer 转换为对应 Shape 的 Tensor
    auto tensor = torch::from_blob(
        buffer.data(),
        shape,
        torch::TensorOptions()
            .dtype(torch::kFloat32)
    );
    // TODO 12:
    // 返回独立拥有数据的 Tensor
    // 注意 buffer 的生命周期
    return tensor.clone();
}

LoadedWeights load_weights(
    const std::filesystem::path& directory
) {
    LoadedWeights result{};

    std::ifstream file(
        directory / "manifest.txt"
    );

    TORCH_CHECK(
        file.is_open(),
        "failed to open manifest.txt"
    );

    // TODO 13:
    // 读取 magic 和 dtype
    // 检查：
    // MINILLM_V1
    // F32LE
    std::string magic;
    std::string dtype;
    file >> magic >> dtype;
    TORCH_CHECK(magic == "MINILLM_V1" && dtype == "F32LE",
                "magic is not MINILLM_V1 or dtype is not F32LE");
    // TODO 14:
    // 读取 ModelConfig 的六个字段
    // 检查文件解析成功
    std::int64_t V , D , H , N , F_DIM;
    double EPS;
    file >> V >> D >> H >> N >> F_DIM >> EPS;
    TORCH_CHECK(file.good(),
                "failed to parse ModelConfig fields");
    result.config = ModelConfig{
        /*vocab_size*/         V,
        /*hidden_size*/        D,
        /*num_heads*/          H,
        /*num_layers*/         N,
        /*intermediate_size*/  F_DIM,
        /*rms_norm_eps*/       EPS,
    };
    // TODO 15:
    // 读取 tensor_count
    // 检查数量合法，例如 1~1000
    int tensor_count;
    file >> tensor_count;
    TORCH_CHECK(tensor_count > 0 && tensor_count <= 1000,
                "tensor_count should gteater than 0 and less than 1000");
    // TODO 16:
    // 循环 tensor_count 次
    for(int i = 0;i<tensor_count;i++){
        // 每次读取：
        // std::string name;
        // std::int64_t rank;
        //
        // 检查 name 合法且没有重复
        // 检查 rank 范围为 1~4
        // 读取 shape
        // 检查流状态
        std::string name;
        std::int64_t rank;
        file >> name >> rank;
        TORCH_CHECK(!name.empty(),
                    "tensor name is empty");
        TORCH_CHECK(result.tensors.find(name) == result.tensors.end(),
                    "duplicate tensor name: ", name);
        TORCH_CHECK(
            name.find_first_not_of(
                "abcdefghijklmnopqrstuvwxyz"
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "0123456789._"
            ) == std::string::npos &&
            name.find("..") == std::string::npos,
            "invalid tensor name: ", name
        );
        TORCH_CHECK(rank > 0 && rank < 5,
                    "rank should > 0 and < 5");
        std::vector<std::int64_t> shape(rank);
        for (std::int64_t j = 0; j < rank; ++j) {
            file >> shape[j];
        }
        TORCH_CHECK(file.good(),
                    "failed to parse tensor shape for: ", name);
        // TODO 17:
        // 拼接 Tensor 文件路径
        // 调用 load_f32_tensor()
        auto tensor_path = directory / (name + ".bin");
        auto tensor = load_f32_tensor(tensor_path, shape);
        // TODO 18:
        // 将 Tensor 加入 result.tensors
        result.tensors.emplace(name, std::move(tensor));
    }

    // TODO 19:
    // 检查没有多余的元数据记录
    // 返回 result
    std::string extra;
    TORCH_CHECK(!(file >> extra),
                "manifest has extra records beyond tensor_count");
    return result;
}


CausalLMParams build_model_params(
    const LoadedWeights& loaded
) {
    CausalLMParams params;

    const auto& tensors = loaded.tensors;
    const auto& config = loaded.config;

    params.decoder.embedding_weight =
        tensors.at("embedding.weight");

    // TODO 20:
    // 检查 num_layers 合法
    // 对 params.decoder.layers reserve
    TORCH_CHECK(config.num_layers > 0,
                "num_layers are illegal");
    params.decoder.layers.reserve(config.num_layers);

    for (std::int64_t i = 0;
         i < config.num_layers;
         ++i) {

        TransformerBlockParams layer;

        std::string prefix =
            "layers." + std::to_string(i);

        layer.norm1_weight =
            tensors.at(prefix + ".norm1.weight");
        
        // TODO 21:
        // 加载 norm2_weight
        layer.norm2_weight =
            tensors.at(prefix + ".norm2.weight");
        // TODO 22:
        // 加载 Attention 的全部参数

        layer.attention.wq =
            tensors.at(prefix + ".attention.wq");

        layer.attention.wk =
            tensors.at(prefix + ".attention.wk");

        layer.attention.wv =
            tensors.at(prefix + ".attention.wv");

        layer.attention.wo =
            tensors.at(prefix + ".attention.wo");

        layer.attention.bq =
            tensors.at(prefix + ".attention.bq");

        layer.attention.bk =
            tensors.at(prefix + ".attention.bk");

        layer.attention.bv =
            tensors.at(prefix + ".attention.bv");

        layer.attention.bo =
            tensors.at(prefix + ".attention.bo");
        // wk, wv, wo
        // bq, bk, bv, bo

        // TODO 23:
        // 加载 FFN 的全部参数
        //
        // w1, b1, w2, b2
        layer.ffn.w1 =
            tensors.at(prefix + ".ffn.w1");
        
        layer.ffn.w2 =
            tensors.at(prefix + ".ffn.w2");

        layer.ffn.b1 =
            tensors.at(prefix + ".ffn.b1");

        layer.ffn.b2 =
            tensors.at(prefix + ".ffn.b2");

        // TODO 24:
        // 将 layer 加入 params.decoder.layers
        params.decoder.layers.emplace_back(std::move(layer));
    }

    // TODO 25:
    // 加载 final_norm_weight
    params.final_norm_weight = tensors.at("final_norm.weight");
    // TODO 26:
    // 加载 lm_head_weight
    params.lm_head_weight = tensors.at("lm_head.weight");
    return params;
}

} // namespace minillm
