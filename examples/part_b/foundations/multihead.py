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
    # 反例：直接 reshape 成 [B,3,T,4] 形状合法，却把同一时刻的不同头排成了“相邻时刻”。
    wrong = [t.reshape(2, 3, 5, 4) for t in (q, k, v)]
    bad = mha.out_proj(F.scaled_dot_product_attention(*wrong).reshape(2, 5, 12))
    assert not torch.allclose(bad, mha(x, x, x, need_weights=False)[0], atol=1e-3)
    mixed = F.scaled_dot_product_attention(*heads)
    merged = mixed.transpose(1, 2).contiguous().reshape(2, 5, 12)
    result = mha.out_proj(merged)
    torch.testing.assert_close(result, mha(x, x, x, need_weights=False)[0])
    # 拼接后乘 W_O 等于各头分别乘自己那 4 列再相加：头在本层只做加法组合。
    w_o = mha.out_proj.weight
    per_head = [mixed[:, h] @ w_o[:, 4 * h : 4 * h + 4].T for h in range(3)]
    torch.testing.assert_close(sum(per_head) + mha.out_proj.bias, result)
    # 查询有 2 个位置，键和值各有 5 个；两条位置轴不必相等。
    query = torch.randn(2, 2, 12, requires_grad=True)
    output, weights = mha(query, x, x, average_attn_weights=False)
    assert output.shape == (2, 2, 12) and weights.shape == (2, 3, 2, 5)
    output.square().mean().backward()
    assert query.grad.abs().sum() > 0
    print(
        "multihead PASS: split/merge equivalence; wrong reshape differs; heads add; cross-attention axes; query gradients"
    )


if __name__ == "__main__":
    main()
