
#include "minillm/kv_cache.h"

#include <stdexcept>
#include <utility>

namespace minillm {

LayerKVCache::LayerKVCache(
    std::int64_t capacity
) : capacity_(capacity) {
    TORCH_CHECK(
        capacity >= 0,
        "capacity must be non-negative"
    );
}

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

    const auto B = key.size(0);
    const auto H = key.size(1);
    const auto new_len = key.size(2);
    const auto d = key.size(3);


    if(capacity_ == 0){
        if (empty()) {
            // TODO 3:
            // 第一次写入缓存
            // clone key 和 value
            // 保存后直接 return
            auto new_key = key.clone();
            auto new_value = value.clone();
            seq_len_ += new_len;
            key_ = std::move(new_key);
            value_ = std::move(new_value);
            return ;
        }

        // TODO 4:
        // 检查新 K/V 与已有缓存的
        // Batch、Head、Head Dimension 一致
        //
        // 允许序列长度不同
        TORCH_CHECK(B == key_.size(0) &&
                    H == key_.size(1) &&
                    d == key_.size(3) &&
                    B == value_.size(0) &&
                    H == value_.size(1) &&
                    d == value_.size(3),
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
        seq_len_ += new_len;
        return ;
    }
    // TODO 2:
    // 检查预分配缓存剩余容量
    // new_len <= capacity_ - seq_len_
    TORCH_CHECK(new_len <= capacity_ - seq_len_,
                "new_len must not greater than capacity_ - seq_len_");

    if (!key_.defined()) {
        // TODO 3:
        // 第一次使用预分配缓存
        //
        // 使用 torch::empty()
        // 创建两个局部 Tensor
        // Shape: [B,H,capacity_,d]
        //
        // 将 key/value 写入前 new_len 个位置
        // 两次写入成功后，再更新 key_ 和 value_
        //
        // 更新 seq_len_
        // 然后 return
        auto key_cache = torch::empty({B,H,capacity_,d},key.options());
        auto value_cache = torch::empty({B,H,capacity_,d},value.options());
        key_cache.narrow(2,0,new_len).copy_(key);
        value_cache.narrow(2,0,new_len).copy_(value);
        key_ = key_cache;
        value_ = value_cache;
        seq_len_ += new_len;
        return ;
    }

    // TODO 4:
    // 检查已有 Storage 和新 K/V 的
    // Batch、Head、Head Dimension 一致
    TORCH_CHECK(B == key_.size(0) &&
            H == key_.size(1) &&
            d == key_.size(3) &&
            B == value_.size(0) &&
            H == value_.size(1) &&
            d == value_.size(3),
            "k/v has wrong Batch、Head、Head Dimension");
    // TODO 5:
    // 使用 narrow() 选择写入区域
    //
    // dim   = 2
    // start = seq_len_
    // length = new_len

    // TODO 6:
    // 使用 copy_() 写入新的 Key 和 Value
    key_.narrow(2,seq_len_,new_len).copy_(key);
    value_.narrow(2,seq_len_,new_len).copy_(value);
    // TODO 7:
    // 两次 copy_() 都成功后
    // 更新 seq_len_
    seq_len_ += new_len;
    return ;

}

torch::Tensor LayerKVCache::key() const {
    // TODO 7:
    // 检查缓存非空
    // 返回 key_
    TORCH_CHECK(!empty(),
                "LayerKVCache is empyt");
    if(capacity_ == 0)  return key_;
    
    auto valid_key = key_.narrow(2,0,seq_len_);
    return valid_key;

}

torch::Tensor LayerKVCache::value() const {
    // TODO 8:
    // 检查缓存非空
    // 返回 value_
    TORCH_CHECK(!empty(),
                "LayerKVCache is empyt");
    if(capacity_ == 0)    return value_;
    auto valid_value = value_.narrow(2,0,seq_len_);
    return valid_value; 
}

std::int64_t LayerKVCache::seq_len() const {
    // TODO 9:
    // 如果缓存为空，返回 0
    // 否则返回序列维度大小
    if(empty()){
        return 0;
    }
    return seq_len_;
}

bool LayerKVCache::empty() const {
    // TODO 10:
    // 根据 Tensor 的 defined() 判断
    return seq_len_ == 0;
}

void LayerKVCache::clear() {
    seq_len_ = 0;

    if (capacity_ == 0) {
        key_ = torch::Tensor();
        value_ = torch::Tensor();
    }
}

std::int64_t LayerKVCache::capacity() const {
    return capacity_;
}



KVCache::KVCache(
    std::int64_t num_layers,
    std::int64_t capacity
) {
    // TODO 10:
    // 检查 num_layers > 0
    // 检查 capacity >= 0
    TORCH_CHECK(num_layers > 0,
                "num_layers must greater than 0");
    TORCH_CHECK(capacity >= 0,
                "capacity must not less than 0");
    // TODO 11:
    // 使用 reserve() 预留 vector 空间
    layers_.reserve(num_layers);
    // TODO 12:
    // 循环构造每层 LayerKVCache
    // 使用 emplace_back(capacity)
    for(size_t i = 0;i<num_layers;i++){
        layers_.emplace_back(capacity); 
    }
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
