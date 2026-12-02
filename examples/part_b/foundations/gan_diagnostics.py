"""模式覆盖和 critic 梯度惩罚示例；二者都不是图像质量证明。"""

import torch
from torch import nn


def mode_coverage(samples, centers=(-2.0, 2.0), sigma=0.1, k=3.0):
    """已知双峰合成问题：距最近峰不超过 kσ 的样本按峰计数的比例。"""
    distance = (samples - torch.tensor(centers)).abs()
    nearest = distance.argmin(dim=1)
    good = distance.min(dim=1).values <= k * sigma
    return tuple(
        float(((nearest == i) & good).float().mean()) for i in range(len(centers))
    )


def main():
    torch.manual_seed(7)
    collapsed = torch.full((256, 1), 2.0)
    balanced = torch.cat(
        [-2 + 0.1 * torch.randn(128, 1), 2 + 0.1 * torch.randn(128, 1)]
    )
    # 挤在两峰之间：按左右两侧计数会显得均衡，但没有一个样本落在峰上。
    between = 0.05 * torch.randn(256, 1)
    assert abs(float((between < 0).float().mean()) - 0.5) < 0.1
    assert mode_coverage(collapsed) == (0.0, 1.0)
    left, right = mode_coverage(balanced)
    assert min(left, right) > 0.45 and left + right > 0.95
    assert mode_coverage(between) == (0.0, 0.0)
    # WGAN-GP 在插值点约束输入梯度范数，不是给概率加 BCE。
    critic = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
    real = 2 + 0.1 * torch.randn(32, 1)
    fake = -2 + 0.1 * torch.randn(32, 1)
    alpha = torch.rand(32, 1)
    mixed = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    score = critic(mixed)
    gradient = torch.autograd.grad(score.sum(), mixed, create_graph=True)[0]
    penalty = (gradient.norm(dim=1) - 1).square().mean()
    # 单独对惩罚项求参数梯度：去掉 create_graph=True，penalty 没有 grad_fn，这里会失败。
    assert penalty.grad_fn is not None
    penalty_grad = torch.autograd.grad(penalty, critic[0].weight, retain_graph=True)[0]
    assert penalty_grad.abs().sum() > 0
    loss = critic(fake).mean() - critic(real).mean() + 10 * penalty
    loss.backward()
    assert critic[0].weight.grad.abs().sum() > 0
    print(
        "gan_diagnostics PASS: mode collapse and off-mode counterexamples; "
        "penalty-only second-order path"
    )


if __name__ == "__main__":
    main()
