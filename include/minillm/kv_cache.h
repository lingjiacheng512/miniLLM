
#pragma once

#include <torch/torch.h>
#include <cstdint>
#include <vector>

namespace minillm {

class LayerKVCache {
public:
    LayerKVCache() = default;

    void append(
        const torch::Tensor& key,
        const torch::Tensor& value
    );

    const torch::Tensor& key() const;

    const torch::Tensor& value() const;

    std::int64_t seq_len() const;

    bool empty() const;

    void clear();

private:
    torch::Tensor key_;
    torch::Tensor value_;
};

class KVCache {
public:
    explicit KVCache(std::int64_t num_layers);

    LayerKVCache& layer(std::int64_t index);

    const LayerKVCache& layer(
        std::int64_t index
    ) const;

    std::int64_t num_layers() const;

    std::int64_t seq_len() const;

    bool empty() const;

    void clear();

private:
    std::vector<LayerKVCache> layers_;
};

} // namespace minillm
    