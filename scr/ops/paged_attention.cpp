#include "minillm/paged_attention.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace minillm {

torch::Tensor make_block_causal_mask(
    std::int64_t query_start_pos,
    std::int64_t query_len,
    std::int64_t block_start_pos,
    std::int64_t block_valid_len
) {
    // TODO 1: 校验位置与长度参数并防溢出
    TORCH_CHECK(query_start_pos >= 0 && 
                query_len > 0 && 
                query_start_pos <= INT64_MAX - query_len,
                "query_start_pos or quer_len is illegal");
    TORCH_CHECK(block_start_pos >= 0 && 
                block_valid_len > 0 &&
                block_start_pos <= INT64_MAX - block_valid_len,
                "block_start_pos or block_valid_len is illegal");
    // TODO 2: 构造分块布尔因果掩码矩阵
    torch::Tensor q_pos = torch::arange(
        query_start_pos , query_start_pos + query_len,torch::TensorOptions().dtype(torch::kInt64)
    );
    torch::Tensor k_pos = torch::arange(
        block_start_pos , block_start_pos + block_valid_len ,torch::TensorOptions().dtype(torch::kInt64)
    );
    q_pos = q_pos.unsqueeze(1);
    k_pos = k_pos.unsqueeze(0);
    auto mask = q_pos < k_pos;
    return mask;
}

torch::Tensor paged_attention(
    const torch::Tensor& query,
    const PagedKVCache& kv_cache,
    std::int64_t layer_idx,
    const BlockTable& block_table
) {
    torch::NoGradGuard no_grad;

    // TODO 3: 校验查询张量层号与页表契约
    TORCH_CHECK(layer_idx >= 0 && layer_idx < kv_cache.config().num_layers,
                "layer_idx is illegal");
    TORCH_CHECK(query.defined(), "query undefined");
    TORCH_CHECK(query.dim() == 4, "query must be [B, H, Q, d]");
    TORCH_CHECK(query.size(0) == 1, "query batch must be 1");
    TORCH_CHECK(query.size(1) == kv_cache.config().num_heads,
                "query num_heads mismatch");
    TORCH_CHECK(query.size(3) == kv_cache.config().head_dim,
                "query head_dim mismatch");
    TORCH_CHECK(query.is_cpu() && query.scalar_type() == torch::kFloat32,
                "query must be CPU f32");
    TORCH_CHECK(!block_table.empty(), "block_table empty");
    TORCH_CHECK(block_table.block_size() == kv_cache.config().block_size,
                "block_table block_size mismatch");
    TORCH_CHECK(query.size(2) >= 1 && query.size(2) <= block_table.num_tokens(),
                "query_len out of range [1, num_tokens]");
    // TODO 4: 初始化在线归约状态与缩放因子
    const auto& cfg = kv_cache.config();
    const std::int64_t H = cfg.num_heads;
    const std::int64_t Q = query.size(2);
    const std::int64_t num_tokens = block_table.num_tokens();
    const std::int64_t query_start_pos = num_tokens - Q;
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    const float neg_inf = -std::numeric_limits<float>::infinity();
    auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
    auto q = query.squeeze(0); 

    auto m   = torch::full({H, Q, 1}, neg_inf, f32);//运行最大值
    auto l = torch::zeros({H,Q,1},f32);//运行指数和
    auto acc = torch::zeros({H, Q, cfg.head_dim}, f32);//累加器
    // TODO 5: 按逻辑块遍历键值并在线归约
    const auto phys = block_table.physical_block_ids();
    for(int i = 0;i<phys.size();i++){
        const std::int64_t block_start_pos = i * cfg.block_size;
        const std::int64_t block_valid_len = std::min(cfg.block_size,block_table.num_tokens() - block_start_pos);
        if(block_valid_len <= 0)    break;
        
        auto k = kv_cache.key_block(layer_idx,phys[i]).narrow(1,0,block_valid_len);
        auto v = kv_cache.value_block(layer_idx,phys[i]).narrow(1,0,block_valid_len);

        auto s = torch::matmul(q,k.transpose(1,2)) * scale;
        auto mask = make_block_causal_mask(query_start_pos,Q,block_start_pos,block_valid_len);
        s.masked_fill_(mask.unsqueeze(0),neg_inf);

        auto block_max = std::get<0>(s.max(-1,true));
        auto m_new = torch::maximum(m,block_max);
        auto exp_s = torch::exp(s-m_new);
        auto alpha = torch::exp(m - m_new);

        l = l*alpha + exp_s.sum(-1,true);
        acc = acc*alpha + torch::matmul(exp_s,v);
        m = m_new;
    }
    // TODO 6: 完成最终归一化并恢复批次维度
    auto output = acc / l;
    return output.unsqueeze(0);
}

torch::Tensor paged_attention_fused(
    const torch::Tensor& query,
    const PagedKVCache& kv_cache,
    std::int64_t layer_idx,
    const BlockTable& block_table
) {
    torch::NoGradGuard no_grad;

    // TODO 1: 校验查询张量页表与缓存连续性契约
        TORCH_CHECK(layer_idx >= 0 && layer_idx < kv_cache.config().num_layers,
                "layer_idx is illegal");
    TORCH_CHECK(query.defined(), "query undefined");
    TORCH_CHECK(query.dim() == 4, "query must be [B, H, Q, d]");
    TORCH_CHECK(query.size(0) == 1, "query batch must be 1");
    TORCH_CHECK(query.size(1) == kv_cache.config().num_heads,
                "query num_heads mismatch");
    TORCH_CHECK(query.size(3) == kv_cache.config().head_dim,
                "query head_dim mismatch");
    TORCH_CHECK(query.is_cpu() && query.scalar_type() == torch::kFloat32,
                "query must be CPU f32");
    TORCH_CHECK(!block_table.empty(), "block_table empty");
    TORCH_CHECK(block_table.block_size() == kv_cache.config().block_size,
                "block_table block_size mismatch");
    TORCH_CHECK(query.size(2) >= 1 && query.size(2) <= block_table.num_tokens(),
                "query_len out of range [1, num_tokens]");

    TORCH_CHECK(kv_cache.key_cache().is_contiguous() && kv_cache.value_cache().is_contiguous(),
                "kv_cache must be contiguous");
    const auto phys = block_table.physical_block_ids();
    for (const auto pid : phys) {
    TORCH_CHECK(pid >= 0 && pid < kv_cache.config().num_blocks,
                "physical_block_id out of cache range");
    }
    // TODO 2: 准备连续指针步长与零初始化输出
    const auto& cfg = kv_cache.config();
    const std::int64_t H = cfg.num_heads;
    const std::int64_t Q = query.size(2);
    const std::int64_t S = cfg.block_size;
    const std::int64_t d = cfg.head_dim;
    const std::int64_t N = cfg.num_blocks;

    const auto stride_h = d * S;
    const auto stride_block = stride_h * H;
    const auto stride_layer = stride_block * N;
    const std::int64_t num_tokens = block_table.num_tokens();
    auto q_c = query.contiguous();
    const float* q_ptr = q_c.data_ptr<float>();
    float* key_ptr = kv_cache.key_cache().data_ptr<float>()
               + layer_idx * stride_layer;
    float* value_ptr = kv_cache.value_cache().data_ptr<float>()
               + layer_idx * stride_layer;

    auto output = torch::zeros({1, H, Q, d},
            torch::TensorOptions().dtype(torch::kFloat32));
    float* o_ptr = output.data_ptr<float>();           
    // TODO 3: 按头与查询位置循环初始化归约状态
    const std::int64_t n_q = H * Q;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));

    std::vector<float> m(n_q,-std::numeric_limits<float>::infinity());
    std::vector<float> l(n_q,0.0f);
    std::vector<float> acc(static_cast<std::size_t>(n_q) * d,0.0f);
    // TODO 4: 截断因果边界并逐块裸指针在线归约
    const std::int64_t query_start_pos = num_tokens - Q;
    for(std::int64_t i = 0;i < phys.size();i++){
        const std::int64_t block_start_pos = i * S;
        const std::int64_t block_valid_len = std::min(S,num_tokens - block_start_pos);
        if(block_valid_len <=0)   break;
        const float* blk_k = key_ptr + phys[i]*stride_block;
        const float* blk_v = value_ptr + phys[i]*stride_block;
        
        for(std::int64_t h = 0;h < H;h++){
            for(std::int64_t q = 0;q < Q;q++){
                const std::int64_t P = query_start_pos + q;
                const std::int64_t qi =  h * Q + q;
                const float* q_row = q_ptr + qi * d;
                
                float block_max = -std::numeric_limits<float>::infinity();
                std::vector<float> s_vals(block_valid_len);
                for (std::int64_t s = 0; s < block_valid_len; ++s) {
                    if (block_start_pos + s > P) {            
                        s_vals[s] = -std::numeric_limits<float>::infinity();
                        continue;
                    }
                    const float* k_row = blk_k + h * stride_h + s * d;
                    float dot = 0.0f;
                    for(std::int64_t k = 0 ;k < d;k++){
                        dot += q_row[k] * k_row[k];  
                    }
                    s_vals[s] = dot * scale;
                    block_max = std::max(block_max,s_vals[s]);
                }
                const float m_new = std::max(m[qi],block_max);
                const float alpha = std::exp(m[qi] - m_new);
                float* acc_row = acc.data() + qi*d;
                for(std::int64_t k = 0 ;k < d;k++)  acc_row[k] *= alpha;
                float l_new = l[qi] * alpha;
                for(std::int64_t s = 0 ;s < block_valid_len;s++){
                    const float e = std::exp(s_vals[s] - m_new);
                    l_new += e;
                    const float* v_row = blk_v + h * stride_h + s * d;
                    for (std::int64_t k = 0; k < d; ++k) acc_row[k] += e * v_row[k];
                }
                l[qi] = l_new;
                m[qi] = m_new;
            }
        }
    // TODO 5: 完成输出行归一化并返回四维张量
        for(std::int64_t h = 0;h < H ;h++){
            for(std::int64_t q = 0; q < Q;q++){
                const std::int64_t qi = h * Q + q;
                const float inv_l = 1.0f / l[qi];
                float* o_row = o_ptr + qi*d;
                const float* acc_row = acc.data() + qi * d;
                for(std::int64_t k = 0; k < d;k++){
                    o_row[k] = acc_row[k] * inv_l;
                }
            }
        }
    }
    return output;
}
} // namespace minillm