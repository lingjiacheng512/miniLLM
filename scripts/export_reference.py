from pathlib import Path

import torch
import torch.nn.functional as F

torch.manual_seed(42)
torch.set_default_dtype(torch.float32)

V = 16
D = 8
H = 2
N = 2
F_DIM = 16
EPS = 1e-5

weights = {}


def random_weight(*shape):
    return torch.randn(*shape) * 0.1


weights["embedding.weight"] = random_weight(V, D)

def rmsnorm(x, weight):
    mean_square = x.square().mean(
        dim=-1,
        keepdim=True
    )

    return x * torch.rsqrt(mean_square + EPS) * weight

def split_heads(x):
    B, T, D = x.shape

    return x.reshape(
        B, T, H, D // H
    ).transpose(1, 2)

def rope(x, position_offset=0):
    B, H, T, d = x.shape

    j = torch.arange(d // 2, dtype=torch.float32)

    freq = 10000.0 ** (-2.0 * j / d)

    positions = torch.arange(
        position_offset,
        position_offset + T,
        dtype=torch.float32
    )

    angles = positions[:, None] * freq[None, :]

    rotation = torch.polar(
        torch.ones_like(angles),
        angles
    )

    pairs = x.reshape(
        B, H, T, d // 2, 2
    ).contiguous()

    complex_x = torch.view_as_complex(pairs)

    rotated = complex_x * rotation[None, None, :, :]

    return torch.view_as_real(rotated).reshape(
        B, H, T, d
    )

def attention(x, prefix, position_offset=0):
    def project(name):
        return F.linear(
            x,
            weights[f"{prefix}.w{name}"],
            weights[f"{prefix}.b{name}"]
        )

    q = split_heads(project("q"))
    k = split_heads(project("k"))
    v = split_heads(project("v"))

    q = rope(q, position_offset)
    k = rope(k, position_offset)

    context = F.scaled_dot_product_attention(
        q, k, v,
        dropout_p=0.0,
        is_causal=True
    )

    B, _, T, _ = context.shape

    merged = context.transpose(1, 2).reshape(
        B, T, D
    )

    return F.linear(
        merged,
        weights[f"{prefix}.wo"],
        weights[f"{prefix}.bo"]
    )

def transformer_block(x, i, position_offset=0):
    prefix = f"layers.{i}"

    norm1 = rmsnorm(
        x,
        weights[f"{prefix}.norm1.weight"]
    )

    u = x + attention(
        norm1,
        f"{prefix}.attention",
        position_offset
    )

    norm2 = rmsnorm(
        u,
        weights[f"{prefix}.norm2.weight"]
    )

    h = F.linear(
        norm2,
        weights[f"{prefix}.ffn.w1"],
        weights[f"{prefix}.ffn.b1"]
    )

    h = torch.relu(h)

    h = F.linear(
        h,
        weights[f"{prefix}.ffn.w2"],
        weights[f"{prefix}.ffn.b2"]
    )

    return u + h

@torch.no_grad()
def forward(token_ids, position_offset=0):
    x = F.embedding(
        token_ids,
        weights["embedding.weight"]
    )

    for i in range(N):
        x = transformer_block(
            x, i, position_offset
        )

    x = rmsnorm(
        x,
        weights["final_norm.weight"]
    )

    return F.linear(
        x,
        weights["lm_head.weight"]
    )



for i in range(N):
    prefix = f"layers.{i}"

    weights[f"{prefix}.norm1.weight"] = torch.ones(D)
    weights[f"{prefix}.norm2.weight"] = torch.ones(D)

    # Attention: Q、K、V、O
    for name in ["q", "k", "v", "o"]:
        weights[f"{prefix}.attention.w{name}"] = \
            random_weight(D, D)

        weights[f"{prefix}.attention.b{name}"] = \
            random_weight(D)

    # FFN
    weights[f"{prefix}.ffn.w1"] = \
        random_weight(F_DIM, D)

    weights[f"{prefix}.ffn.b1"] = \
        random_weight(F_DIM)

    weights[f"{prefix}.ffn.w2"] = \
        random_weight(D, F_DIM)

    weights[f"{prefix}.ffn.b2"] = \
        random_weight(D)

weights["final_norm.weight"] = torch.ones(D)
weights["lm_head.weight"] = random_weight(V, D)

token_ids = torch.tensor([
    [1, 3, 5, 7, 9],
    [2, 4, 6, 8, 10]
], dtype=torch.int64)

logits = forward(token_ids)

print("logits shape:", logits.shape)
print("last logits:", logits[:, -1, :])
print("predicted:", logits[:, -1, :].argmax(-1))


def export_model(directory, tensors):
    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    with (directory / "manifest.txt").open(
        "w", encoding="utf-8"
    ) as f:

        f.write("MINILLM_V1 F32LE\n")

        f.write(
            f"{V} {D} {H} {N} "
            f"{F_DIM} {EPS}\n"
        )

        # TODO 1:
        # 写入 Tensor 总数量
        f.write(f"{len(tensors)}\n")
        for name, tensor in tensors.items():

            # TODO 2:
            # 将 tensor 转换为连续的
            # CPU Float32 NumPy Array
            ans = tensor.detach().cpu().contiguous().numpy()
            # TODO 3:
            # 保存为 directory / f"{name}.bin"
            ans.astype("<f4", copy=False).tofile(directory / f"{name}.bin")
            # TODO 4:
            # 将 name、rank、shape
            # 写入 manifest.txt
            shape = list(ans.shape)
            rank = len(shape)
            dims = " ".join(str(int(s)) for s in shape)
            f.write(f"{name} {rank} {dims}\n")


export_tensors = dict(weights)

export_tensors["reference.logits"] = logits
export_tensors["reference.last_logits"] = logits[:, -1, :]

export_model(
    "weights/tiny_model",
    export_tensors
)


