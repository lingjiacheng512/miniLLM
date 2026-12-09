
#include "minillm/kv_cache.h"

#include <stdexcept>
#include <utility>

namespace minillm {

void LayerKVCache::append(
    const torch::Tensor& key,
    const torch::Tensor& value
) {
    // TODO 1:
    // 检查 key、value 均已 defined
    // 均为四维 Tensor
    // Shape 完全相同
    // 非空、CPU Float32
    TORCH_CHECK(key.defined() && value.defined(),
                "key and value must defined");
    TORCH_CHECK(key.dim() == 4 && value.dim() == 4,
                "key and value must be 4 dims tensor");
    TORCH_CHECK(key.sizes().equals(value.sizes()),
                "key shape must equal to value shape");
    TORCH_CHECK(key.numel() > 0 && value.numel() > 0,
                "key and value must not empyt");
    TORCH_CHECK(key.device().is_cpu() &&
                value.device().is_cpu() &&
                key.dtype() == torch::kFloat32 &&
                value.dtype() == torch::kFloat32,
                "key and value should be cpu float32");
    // TODO 2:
    // 检查新增 K/V 的所有元素有限
    TORCH_CHECK(key.isfinite().all().item<bool>() &&
                value.isfinite().all().item<bool>(),
                "key or value has infinite item");
    if (empty()) {
        // TODO 3:
        // 第一次写入缓存
        // clone key 和 value
        // 保存后直接 return
    auto new_key = key.clone();
    auto new_value = value.clone();

    key_ = std::move(new_key);
    value_ = std::move(new_value);
        return ;
    }

    // TODO 4:
    // 检查新 K/V 与已有缓存的
    // Batch、Head、Head Dimension 一致
    //
    // 允许序列长度不同
    TORCH_CHECK(key.size(0) == key_.size(0) &&
                key.size(1) == key_.size(1) &&
                key.size(3) == key_.size(3) &&
                value.size(0) == value_.size(0) &&
                value.size(1) == value_.size(1) &&
                value.size(3) == value_.size(3),
                "k/v has wrong Batch、Head、Head Dimension");
    // TODO 5:
    // 使用 torch::cat()
    // 沿 dim=2 拼接旧 K/V 和新 K/V
    //
    // 先生成两个局部 Tensor：
    // new_key_cache
    // new_value_cache
    auto new_key_cache = torch::cat({key_,key},2);
    auto new_value_cache = torch::cat({value_,value},2);
    // TODO 6:
    // 两次拼接都成功后
    // 更新 key_ 和 value_
    key_ = std::move(new_key_cache);
    value_ = std::move(new_value_cache);
    return ;
}

const torch::Tensor& LayerKVCache::key() const {
    // TODO 7:
    // 检查缓存非空
    // 返回 key_
    TORCH_CHECK(!empty(),
                "LayerKVCache is empyt");
    return key_;

}

const torch::Tensor& LayerKVCache::value() const {
    // TODO 8:
    // 检查缓存非空
    // 返回 value_
    TORCH_CHECK(!empty(),
                "LayerKVCache is empyt");
    return value_;
}

std::int64_t LayerKVCache::seq_len() const {
    // TODO 9:
    // 如果缓存为空，返回 0
    // 否则返回序列维度大小
    if(empty()){
        return 0;
    }
    return key_.size(2);
}

bool LayerKVCache::empty() const {
    // TODO 10:
    // 根据 Tensor 的 defined() 判断
    return !key_.defined();
}

void LayerKVCache::clear() {
    // TODO 11:
    // 重置 key_ 和 value_
    // 使两个 Tensor 都变为 undefined
    key_ = torch::Tensor();
    value_ = torch::Tensor();
}


KVCache::KVCache(std::int64_t num_layers) {
    // TODO 12:
    // 检查 num_layers > 0
    // 使用 resize 创建对应数量的 LayerKVCache
    TORCH_CHECK(num_layers > 0,
                "num_layers must greater than 0");
    layers_.resize(num_layers);
}

LayerKVCache& KVCache::layer(
    std::int64_t index
) {
    // TODO 13:
    // 检查 index 合法
    // 返回对应缓存对象的引用
    TORCH_CHECK(index >= 0 && index < layers_.size(),
                "index is illegal");
    return layers_[index];
}

const LayerKVCache& KVCache::layer(
    std::int64_t index
) const {
    // TODO 14:
    // 检查 index 合法
    // 返回 const 引用
    TORCH_CHECK(index >= 0 && index < layers_.size(),
                "index is illegal");
    return layers_[index];
}

std::int64_t KVCache::num_layers() const {
    // TODO 15:
    // 返回 layers_.size()
    return layers_.size();
}

std::int64_t KVCache::seq_len() const {
    // TODO 16:
    // 获取第一层缓存长度
    // 检查所有层缓存长度完全相同
    // 返回该长度
    std::int64_t len = layers_.front().seq_len();
    bool same = std::all_of(layers_.begin(), layers_.end(),
        [&](const LayerKVCache& l) { return l.seq_len() == len; });
    TORCH_CHECK(same, "layers seq_len mismatch");
    return len;
}

bool KVCache::empty() const {
    // TODO 17:
    // 判断整个缓存长度是否为 0
    if(seq_len() == 0){
        return true;
    }
    return false;
}

void KVCache::clear() {
    // TODO 18:
    // 遍历所有 LayerKVCache
    // 调用各层 clear()
    //
    // 注意：不要删除 layers_ 中的对象
    for (auto& l : layers_) l.clear();
    return ;
}

} // namespace minillm
