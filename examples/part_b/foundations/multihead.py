"""拆开多头再合并，并与 PyTorch MHA 核对；另做交叉注意力。"""

import torch
from torch import nn
from torch.nn import functional as F


def main():
    torch.manual_seed(7)
    mha = nn.MultiheadAttention(12, 3, dropout=0.0, batch_first=True).eval()
    x = torch.randn(2, 5, 12)
    # 一次投影得到 Q/K/V，拆成 3 个头，每头 4 维。
    q, k, v = F.linear(x, mha.in_proj_weight, mha.in_proj_bias).chunk(3, -1)
    heads = [t.reshape(2, 5, 3, 4).transpose(1, 2) for t in (q, k, v)]
    mixed = F.scaled_dot_product_attention(*heads)
    merged = mixed.transpose(1, 2).contiguous().reshape(2, 5, 12)
    result = mha.out_proj(merged)
    torch.testing.assert_close(result, mha(x, x, x, need_weights=False)[0])
    # 查询有 2 个位置，键和值各有 5 个；两条位置轴不必相等。
    query = torch.randn(2, 2, 12, requires_grad=True)
    output, weights = mha(query, x, x, average_attn_weights=False)
    assert output.shape == (2, 2, 12) and weights.shape == (2, 3, 2, 5)
    output.square().mean().backward()
    assert query.grad.abs().sum() > 0
    print(
        "multihead PASS: split/merge equivalence; cross-attention axes; query gradients"
    )


if __name__ == "__main__":
    main()
