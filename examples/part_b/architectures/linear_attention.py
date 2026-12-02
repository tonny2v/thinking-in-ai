"""核线性注意力的矩阵/递推等价，以及 delta 写入的最小例子。"""

import torch
from torch.nn import functional as F


def recurrent(q, k, v, state=None):
    """q/k 已经过正值特征映射；状态为键值外积和与键向量和。"""
    batch, _, dk = q.shape
    dv = v.size(-1)
    if state is None:
        memory = torch.zeros(batch, dk, dv, dtype=q.dtype)
        normalizer = torch.zeros(batch, dk, dtype=q.dtype)
    else:
        memory, normalizer = state
    outputs = []
    for query, key, value in zip(q.unbind(1), k.unbind(1), v.unbind(1)):
        memory = memory + key[:, :, None] * value[:, None, :]
        normalizer = normalizer + key
        numerator = torch.einsum("bd,bdv->bv", query, memory)
        denominator = (
            (query * normalizer).sum(-1, keepdim=True).clamp_min(1e-12)
        )
        outputs.append(numerator / denominator)
    return torch.stack(outputs, 1), (memory, normalizer)


def chunkwise(q, k, v, chunk):
    """分块并行形式：块内用带因果掩码的小矩阵，块间只传 (S, z)。"""
    batch, length, dk = q.shape
    memory = torch.zeros(batch, dk, v.size(-1), dtype=q.dtype)
    normalizer = torch.zeros(batch, dk, dtype=q.dtype)
    outputs = []
    for start in range(0, length, chunk):
        query, key, value = (x[:, start : start + chunk] for x in (q, k, v))
        intra = (query @ key.transpose(-1, -2)).tril()
        numerator = query @ memory + intra @ value
        denominator = query @ normalizer[..., None] + intra.sum(-1, keepdim=True)
        outputs.append(numerator / denominator.clamp_min(1e-12))
        memory = memory + key.transpose(-1, -2) @ value
        normalizer = normalizer + key.sum(1)
    return torch.cat(outputs, 1)


def main():
    torch.manual_seed(7)
    raw_q, raw_k, v = [
        torch.randn(2, 8, 4, dtype=torch.float64, requires_grad=True)
        for _ in range(3)
    ]
    q, k = F.elu(raw_q) + 1, F.elu(raw_k) + 1
    score = (q @ k.transpose(-1, -2)).tril()
    matrix_output = (score / score.sum(-1, keepdim=True)) @ v
    state_output, _ = recurrent(q, k, v)
    torch.testing.assert_close(matrix_output, state_output)
    state_output.square().mean().backward()
    assert all(t.grad.abs().sum() > 0 for t in [raw_q, raw_k, v])
    first, state = recurrent(q[:, :3], k[:, :3], v[:, :3])
    second, _ = recurrent(q[:, 3:], k[:, 3:], v[:, 3:], state)
    torch.testing.assert_close(state_output, torch.cat([first, second], 1))
    # L=8、C=3 切成 3/3/2 三块，对应图 2.24-1 的分块形式。
    torch.testing.assert_close(chunkwise(q, k, v, chunk=3), state_output)

    # Delta 更新不是简单累加：单位 key 下，beta=1 可校正该 key 的读取误差。
    key = F.normalize(torch.randn(4, dtype=torch.float64), dim=0)
    target = torch.randn(3, dtype=torch.float64)
    memory = torch.randn(4, 3, dtype=torch.float64)
    error = target - key @ memory
    updated = memory + key[:, None] * error[None]
    torch.testing.assert_close(key @ updated, target)
    print(
        "linear_attention PASS: matrix=recurrent; Q/K/V gradients; state carry; chunkwise form; delta correction"
    )


if __name__ == "__main__":
    main()
