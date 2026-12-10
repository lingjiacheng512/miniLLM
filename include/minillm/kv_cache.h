
#pragma once

#include <torch/torch.h>
#include <cstdint>
#include <vector>

namespace minillm {

class LayerKVCache {
public:
    explicit LayerKVCache(
        std::int64_t capacity = 0
    );

    void append(
        const torch::Tensor& key,
        const torch::Tensor& value
    );

    torch::Tensor key() const;

    torch::Tensor value() const;

    std::int64_t seq_len() const;

    std::int64_t capacity() const;

    bool empty() const;

    void clear();

private:
    torch::Tensor key_;
    torch::Tensor value_;

    std::int64_t capacity_ = 0;
    std::int64_t seq_len_ = 0;
};

class KVCache {
public:
    explicit KVCache(
        std::int64_t num_layers,
        std::int64_t capacity = 0
    );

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
    