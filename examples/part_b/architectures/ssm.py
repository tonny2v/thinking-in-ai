"""固定 SSM 的递推/卷积等价，以及简化输入选择性状态更新。"""

import torch
from torch import nn
from torch.nn import functional as F


def recurrent(x, decay, write, read):
    """标量输入经过 N 维状态；decay/write/read 固定时是线性时不变系统。"""
    state = torch.zeros(x.size(0), decay.numel(), dtype=x.dtype)
    outputs = []
    for token in x.unbind(1):
        state = decay * state + token[:, None] * write
        outputs.append((state * read).sum(-1))
    return torch.stack(outputs, 1)


def selective(x, initial=None):
    """只保留选择性机制，不是完整 Mamba：步长和写入随当前输入变化。"""
    state = torch.zeros_like(x[:, 0]) if initial is None else initial
    outputs = []
    for token in x.unbind(1):
        delta = F.softplus(token)
        # A=-1；离散衰减 exp(delta*A) 在 (0,1)，有效时间尺度由输入决定。
        decay = torch.exp(-delta)
        state = decay * state + (1 - decay) * token
        outputs.append(state)
    return torch.stack(outputs, 1), state


def main():
    torch.manual_seed(7)
    x = torch.randn(2, 12, dtype=torch.float64)
    a = -torch.tensor([0.2, 0.5, 1.0], dtype=x.dtype)
    step = torch.tensor(0.3, dtype=x.dtype)
    decay = (step * a).exp()
    # 零阶保持下的离散写入系数；这里只用对角且非零的 A。
    write = torch.expm1(step * a) / a
    read = nn.Parameter(torch.tensor([0.5, -0.2, 0.8], dtype=x.dtype))
    sequence = recurrent(x, decay, write, read)
    kernel = (
        (decay[:, None] ** torch.arange(12)) * write[:, None] * read[:, None]
    ).sum(0)
    convolution = F.conv1d(x[:, None], kernel.flip(0)[None, None], padding=11)[
        :, 0, :12
    ]
    torch.testing.assert_close(sequence, convolution)
    sequence.square().mean().backward()
    assert read.grad.abs().sum() > 0

    # 分段携带状态应与整段处理一致，且未来扰动不能改变过去输出。
    full, _ = selective(x)
    first, state = selective(x[:, :5])
    second, _ = selective(x[:, 5:], state)
    torch.testing.assert_close(full, torch.cat([first, second], 1))
    changed = x.clone()
    changed[:, 6:] += 100
    torch.testing.assert_close(full[:, :6], selective(changed)[0][:, :6])
    print(
        "ssm PASS: recurrent=convolution; read gradients; selective state carry; causality"
    )


if __name__ == "__main__":
    main()
