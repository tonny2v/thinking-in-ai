"""微型 DiT 噪声训练与 DDPM 采样链；不是图像生成质量评测。"""

import torch
from torch import nn
from torch.nn import functional as F
from dit import AdaptiveBlock


class NoiseDiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(4, 16, 2, stride=2)
        self.position = nn.Parameter(torch.randn(1, 16, 16) * 0.02)
        self.time = nn.Sequential(
            nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 16)
        )
        self.block = AdaptiveBlock()
        self.output = nn.Linear(16, 16)

    def forward(self, noisy, time):
        tokens = self.patch(noisy).flatten(2).transpose(1, 2) + self.position
        predicted = self.output(self.block(tokens, self.time(time[:, None])))
        return (
            predicted.reshape(-1, 4, 4, 4, 2, 2)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(-1, 4, 8, 8)
        )


def noising(clean, noise, t, cumulative):
    """t 是离散噪声时间，不是图像或视频的时间轴。"""
    a = cumulative[t, None, None, None]
    return a.sqrt() * clean + (1 - a).sqrt() * noise


def main():
    torch.manual_seed(7)
    steps = 32
    # 短教学日程也要让末态接近标准噪声，不能仍含大量原始信号。
    beta = torch.linspace(0.005, 0.3, steps)
    alpha = 1 - beta
    cumulative = alpha.cumprod(0)
    assert cumulative[-1] < 0.01
    previous = torch.cat([torch.ones(1), cumulative[:-1]])
    variance = beta * (1 - previous) / (1 - cumulative)
    model = NoiseDiT()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    # 合成 latent 是低方差高斯；验证使用固定、独立的噪声样本。
    clean = 0.1 * torch.randn(8, 4, 8, 8)
    noise = torch.randn_like(clean)
    times = torch.arange(8) + 4
    validation = noising(clean, noise, times, cumulative)
    with torch.no_grad():
        before = F.mse_loss(
            model(validation, times.float() / (steps - 1)), noise
        ).item()
    for _ in range(120):
        x0 = 0.1 * torch.randn(8, 4, 8, 8)
        epsilon = torch.randn_like(x0)
        # 覆盖采样会用到的所有离散时间，包括最后一步对应的 0。
        t = torch.randint(0, steps, (8,))
        loss = F.mse_loss(
            model(noising(x0, epsilon, t, cumulative), t.float() / (steps - 1)),
            epsilon,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        after = F.mse_loss(
            model(validation, times.float() / (steps - 1)), noise
        ).item()
        generated = torch.randn(2, 4, 8, 8)
        for t in reversed(range(steps)):
            predicted = model(generated, torch.full((2,), t / (steps - 1)))
            generated = (
                generated - beta[t] * predicted / (1 - cumulative[t]).sqrt()
            ) / alpha[t].sqrt()
            if t:
                generated += variance[t].sqrt() * torch.randn_like(generated)
    assert after < before and torch.isfinite(generated).all()
    print(
        f"diffusion_transformer PASS: synthetic epsilon MSE {before:.4f}->{after:.4f}; complete reverse chain finite (not image quality)"
    )


if __name__ == "__main__":
    main()
