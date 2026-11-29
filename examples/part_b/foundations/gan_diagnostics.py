"""模式覆盖和 critic 梯度惩罚示例；二者都不是图像质量证明。"""

import torch
from torch import nn


def mode_coverage(samples):
    """对已知的双峰合成问题，统计两侧是否都出现样本。"""
    return float((samples < 0).float().mean()), float(
        (samples >= 0).float().mean()
    )


def main():
    torch.manual_seed(7)
    collapsed = torch.full((256, 1), 2.0)
    balanced = torch.cat(
        [-2 + 0.1 * torch.randn(128, 1), 2 + 0.1 * torch.randn(128, 1)]
    )
    assert mode_coverage(collapsed) == (0.0, 1.0)
    assert mode_coverage(balanced) == (0.5, 0.5)
    # WGAN-GP 在插值点约束输入梯度范数，不是给概率加 BCE。
    critic = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
    real = 2 + 0.1 * torch.randn(32, 1)
    fake = -2 + 0.1 * torch.randn(32, 1)
    alpha = torch.rand(32, 1)
    mixed = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    score = critic(mixed)
    gradient = torch.autograd.grad(score.sum(), mixed, create_graph=True)[0]
    penalty = (gradient.norm(dim=1) - 1).square().mean()
    loss = critic(fake).mean() - critic(real).mean() + 10 * penalty
    loss.backward()
    assert critic[0].weight.grad.abs().sum() > 0
    print(
        "gan_diagnostics PASS: mode collapse counterexample; gradient-penalty path"
    )


if __name__ == "__main__":
    main()
