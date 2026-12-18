"""用高斯边缘场比较 Euler 反向积分与 MeanFlow 的区间更新。"""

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

    # 采样时没有配对，只能积分边缘速度 E[ε−x0 | xt, t]。
    # 本例数据与噪声同为 N(0, I)，边缘速度有闭式解 (2t−1)/(2t²−2t+1)·x。
    def marginal_velocity(x, s):
        return (2 * s - 1) / (2 * s * s - 2 * s + 1) * x

    big_clean, big_noise = torch.randn(200_000, 2), torch.randn(200_000, 2)
    big_t = torch.rand(200_000, 1)
    big_xt = (1 - big_t) * big_clean + big_t * big_noise
    floor = (big_noise - big_clean - marginal_velocity(big_xt, big_t)).square().mean()
    assert abs(floor.item() - torch.pi / 2) < 0.02  # 最优网络的 MSE 下界是 π/2，不是 0
    # 边缘场对 x 线性，从 x=1 出发的终点就是输出标准差与目标之比。
    scale = {}
    for steps in (1, 4, 16, 64):
        current = torch.ones(1, 2)
        for k in range(steps):
            current = current - marginal_velocity(current, 1 - k / steps) / steps
        scale[steps] = current[0, 0].item()
    assert scale[1] == 0.0  # 一步 Euler 把所有噪声都送到数据均值
    assert abs(scale[4] - 0.72) < 1e-6 and abs(scale[16] - 0.9227) < 1e-4
    assert abs(scale[64] - 0.9801) < 1e-4

    # 数据标准差改为 sigma，噪声仍为标准高斯。沿边缘轨迹，z_s / a(s) 不变。
    def a(s, sigma):
        return ((1 - s) ** 2 * sigma**2 + s**2) ** 0.5

    def average_velocity(z, r, t, sigma):
        assert 0 <= r < t <= 1  # 这里只算正长度区间
        z_r = z * (a(r, sigma) / a(t, sigma))
        return (z - z_r) / (t - r)

    # 把精确平均速度代入采样式，比较直接到 0 和经 0.5 中转。
    for sigma in (1.0, 2.0):
        one_step = noise - average_velocity(noise, 0, 1, sigma)
        half = noise - 0.5 * average_velocity(noise, 0.5, 1, sigma)
        two_steps = half - 0.5 * average_velocity(half, 0, 0.5, sigma)
        torch.testing.assert_close(one_step, sigma * noise)
        torch.testing.assert_close(half, noise * (1 + sigma**2) ** 0.5 / 2)
        torch.testing.assert_close(two_steps, one_step)

    print(
        "flow_matching PASS: path endpoints, conditional velocity gradient, "
        "reverse-time oracle integration, marginal-field Euler error, MeanFlow intervals"
    )


if __name__ == "__main__":
    main()
