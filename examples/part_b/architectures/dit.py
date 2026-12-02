"""带 adaLN-Zero 的最小 latent Transformer；非预训练 DiT。"""

import torch
from torch import nn


class AdaptiveBlock(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(width, 2, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(width, 32), nn.GELU(), nn.Linear(32, width)
        )
        self.modulation = nn.Linear(width, 6 * width)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x, condition):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(
            condition
        ).chunk(6, -1)
        # 条件调节归一化后的状态；门控控制向残差写入多少。
        h = self.norm(x) * (1 + scale1[:, None]) + shift1[:, None]
        x = x + gate1[:, None] * self.attn(h, h, h, need_weights=False)[0]
        h = self.norm(x) * (1 + scale2[:, None]) + shift2[:, None]
        return x + gate2[:, None] * self.ffn(h)


def main():
    torch.manual_seed(7)
    latent = torch.randn(2, 4, 8, 8)
    patch = nn.Conv2d(4, 16, 2, stride=2)
    tokens = patch(latent).flatten(2).transpose(1, 2)
    position = nn.Parameter(torch.randn(1, 16, 16) * 0.02)
    tokens = tokens + position
    time = nn.Linear(1, 16)
    condition = time(torch.tensor([[0.2], [0.8]]))
    block = AdaptiveBlock()
    # 零初始化的写入门使 block 开始时为恒等映射。
    torch.testing.assert_close(block(tokens, condition), tokens)
    output = nn.Linear(16, 16)(block(tokens, condition))
    restored = (
        output.reshape(2, 4, 4, 4, 2, 2)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(2, 4, 8, 8)
    )
    restored.square().mean().backward()
    chunks = block.modulation.weight.grad.reshape(6, 16, 16).abs().sum((1, 2))
    # 只有两个 gate 行有梯度；shift/scale、注意力、FFN 与时间编码被零门或零权重挡住。
    assert chunks[2] > 0 and chunks[5] > 0
    assert chunks[[0, 1, 3, 4]].sum() == 0
    assert block.attn.in_proj_weight.grad.abs().sum() == 0
    assert block.ffn[0].weight.grad.abs().sum() == 0
    assert time.weight.grad.abs().sum() == 0
    print(
        "dit PASS: latent patches, position/time conditioning, zero-gated identity, unpatchify, modulation gradients"
    )


if __name__ == "__main__":
    main()
