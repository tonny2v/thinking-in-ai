"""DDPM 的正向噪声、噪声目标与一步反向公式；不声称完成生成训练。"""

import torch
from torch import nn


def main():
    torch.manual_seed(7)
    beta = torch.linspace(0.0001, 0.02, 100)
    alpha = 1 - beta
    cumulative = alpha.cumprod(0)
    previous = torch.cat([torch.ones(1), cumulative[:-1]])
    t = torch.tensor([10, 80])
    x0, noise = torch.randn(2, 3), torch.randn(2, 3)
    a = cumulative[t, None]
    # 一次直接采样任意噪声强度，不需要逐步跑正向链。
    xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
    recovered = (xt - (1 - a).sqrt() * noise) / a.sqrt()
    torch.testing.assert_close(recovered, x0)

    # 网络接收 x_t 和归一化时间，预测实际加入的 epsilon。
    denoiser = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 3))
    predicted_noise = denoiser(torch.cat([xt, t[:, None] / 99], -1))
    nn.functional.mse_loss(predicted_noise, noise).backward()
    assert denoiser[0].weight.grad.abs().sum() > 0

    # DDPM 均值公式和后验方差；最后一步方差为 0。
    mean = (
        xt - beta[t, None] * predicted_noise.detach() / (1 - a).sqrt()
    ) / alpha[t, None].sqrt()
    variance = beta * (1 - previous) / (1 - cumulative)
    assert variance[0] == 0 and torch.isfinite(mean).all()
    sample = mean + variance[t, None].sqrt() * torch.randn_like(mean)
    assert sample.shape == x0.shape
    print(
        "diffusion PASS: closed-form noising, oracle reconstruction, epsilon loss, reverse-step dimensions"
    )


if __name__ == "__main__":
    main()
