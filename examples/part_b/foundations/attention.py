"""手算注意力，与 SDPA 对比，检查因果掩码和 Q/K/V 梯度。"""

import math
import torch
from torch.nn import functional as F


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    # 形状是 [批次, 头, 位置, 每头维度]；先明确每条轴。
    q, k, v = [torch.randn(2, 2, 4, 3, requires_grad=True) for _ in range(3)]
    allowed = torch.ones(4, 4, dtype=torch.bool).tril()
    # 先打分，再屏蔽，最后沿键的位置归一化。
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(3)
    weights = scores.masked_fill(~allowed, float("-inf")).softmax(-1)
    output = weights @ v
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 2, 4))
    torch.testing.assert_close(
        output, F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    )
    # 扰动未来位置的查询、键和值，检查较早的查询结果是否保持不变；
    # 只改 V 查不出经由 Q/K 的泄漏，例如沿查询轴做 softmax。
    future = [t.detach().clone() for t in (q, k, v)]
    for t in future:
        t[:, :, 2:] += 100
    torch.testing.assert_close(
        output[:, :, :2],
        F.scaled_dot_product_attention(*future, attn_mask=allowed)[:, :, :2],
    )
    # SDPA 的 True 是允许；MHA 的布尔 True 是屏蔽，所以这里传 ~allowed。
    mha = torch.nn.MultiheadAttention(6, 2, batch_first=True)
    x = torch.randn(2, 4, 6)
    mha_weights = mha(x, x, x, attn_mask=~allowed, average_attn_weights=False)[1]
    assert (mha_weights[..., ~allowed] == 0).all()
    output.square().mean().backward()
    assert all(t.grad.abs().sum() > 0 for t in [q, k, v])
    print("first-head causal weights =", weights[0, 0].detach().tolist())
    print(
        "attention PASS: normalized rows; explicit=SDPA; mask semantics; future isolation; Q/K/V gradients"
    )


if __name__ == "__main__":
    main()
