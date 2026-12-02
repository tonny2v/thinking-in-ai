"""DDPM 的正向噪声、噪声目标与一步反向公式；不声称完成生成训练。"""

import torch
from torch import nn


def main():
    torch.manual_seed(7)
    # DDPM 端点是为 T=1000 设的；T=100 时按 1000/T 放大，最后一步才接近纯噪声。
    beta = torch.linspace(0.0001 * 10, 0.02 * 10, 100)
    alpha = 1 - beta
    cumulative = alpha.cumprod(0)
    assert cumulative[-1] < 1e-4
    previous = torch.cat([torch.ones(1), cumulative[:-1]])
    t = torch.tensor([10, 50])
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

    # DDPM 均值与后验方差 β̃；下标 0 即论文 t=1，β̃ 在此为 0。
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
