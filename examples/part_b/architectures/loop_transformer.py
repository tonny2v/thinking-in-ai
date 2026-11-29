"""共享同一 Transformer 块沿深度循环；不等同于生成更多 token。"""

import copy
import torch
from torch import nn


class SharedBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(12)
        self.attention = nn.MultiheadAttention(
            12, 3, dropout=0.0, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(12, 24), nn.GELU(), nn.Linear(24, 12)
        )

    def forward(self, x):
        blocked = torch.ones(x.size(1), x.size(1), dtype=torch.bool).triu(1)
        h = self.norm(x)
        x = (
            x
            + self.attention(h, h, h, attn_mask=blocked, need_weights=False)[0]
        )
        return x + self.ffn(self.norm(x))


def main():
    torch.manual_seed(7)
    shared = SharedBlock()
    first, second = copy.deepcopy(shared), copy.deepcopy(shared)
    x = torch.randn(2, 4, 12)
    tied = shared(shared(x))
    untied = second(first(x))
    torch.testing.assert_close(tied, untied)
    tied.square().mean().backward()
    untied.square().mean().backward()
    # 共享参数的梯度等于两次使用位置的梯度之和。
    torch.testing.assert_close(
        shared.ffn[0].weight.grad,
        first.ffn[0].weight.grad + second.ffn[0].weight.grad,
    )
    assert sum(p.numel() for p in shared.parameters()) * 2 == sum(
        p.numel() for m in [first, second] for p in m.parameters()
    )
    print(
        "loop_transformer PASS: tied/untied forward, summed shared gradients, parameter-count distinction"
    )


if __name__ == "__main__":
    main()
