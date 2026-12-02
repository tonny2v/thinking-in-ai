"""固定槽位重排与逐 token FFN 的教学实现，不复现工业训练成绩。"""

import torch
from torch import nn


def shuffle_heads(x):
    """N 个 token 各分 N 头；把相同编号的头拼为新的 token。"""
    batch, tokens, width = x.shape
    if width % tokens:
        raise ValueError("教学设定要求隐藏维能被固定槽位数整除")
    return (
        x.reshape(batch, tokens, tokens, width // tokens)
        .transpose(1, 2)
        .reshape(batch, tokens, width)
    )


class SlotMixer(nn.Module):
    def __init__(self, slots=4, width=16):
        super().__init__()
        self.slots = slots
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(width, 2 * width),
                    nn.ReLU(),
                    nn.Linear(2 * width, width),
                )
                for _ in range(slots)
            ]
        )

    def forward(self, x):
        if x.size(1) != self.slots:
            raise ValueError("槽位数量必须与参数组匹配")
        mixed = x + shuffle_heads(x)
        return torch.stack(
            [
                mixed[:, i] + expert(mixed[:, i])
                for i, expert in enumerate(self.experts)
            ],
            1,
        )


def main():
    torch.manual_seed(7)
    x = torch.arange(64.0).reshape(1, 4, 16)
    moved = shuffle_heads(x)
    # 纯重排不丢数；此教学排列两次恢复原布局。
    torch.testing.assert_close(shuffle_heads(moved), x)
    assert moved[0, 0].tolist() == list(range(4)) + list(range(16, 20)) + list(
        range(32, 36)
    ) + list(range(48, 52))
    model = SlotMixer()
    # 残差后反对称分量消失：交换 x_0^(1) 与 x_1^(0)，输入改变而输出逐位不变。
    swapped = x.clone()
    swapped[0, 0, 4:8], swapped[0, 1, 0:4] = x[0, 1, 0:4], x[0, 0, 4:8]
    assert not torch.equal(swapped, x)
    with torch.no_grad():
        assert torch.equal(model(x / 64), model(swapped / 64))
    model(x / 64).square().mean().backward()
    assert all(
        expert[0].weight.grad.abs().sum() > 0 for expert in model.experts
    )
    print(
        "rankmixer PASS: parameter-free head routing, preserved values, fixed-slot FFN gradients"
    )


if __name__ == "__main__":
    main()
