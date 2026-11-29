"""固定时间方向的条件流匹配与 Euler 反向积分。"""

import torch
from torch import nn


def main():
    torch.manual_seed(7)
    clean, noise = torch.randn(32, 2), torch.randn(32, 2)
    t = torch.rand(32, 1)
    # 约定 t=0 是数据，t=1 是噪声；速度朝数据到噪声的方向。
    xt = (1 - t) * clean + t * noise
    target_velocity = noise - clean
    field = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 2))
    loss = nn.functional.mse_loss(
        field(torch.cat([xt, t], -1)), target_velocity
    )
    loss.backward()
    assert field[0].weight.grad.abs().sum() > 0

    # 用理想速度核对符号，不把它称为学习网络的生成效果。
    current = noise.clone()
    for _ in range(16):
        current = current - target_velocity / 16
    torch.testing.assert_close(current, clean, atol=1e-6, rtol=1e-5)
    print(
        "flow_matching PASS: path endpoints, conditional velocity gradient, reverse-time oracle integration"
    )


if __name__ == "__main__":
    main()
