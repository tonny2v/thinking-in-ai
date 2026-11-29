"""一维 GAN 的两条更新路径；只检查计算机制，不保证生成分布收敛。"""

import torch
from torch import nn


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    # 生成器输出样本；判别器输出原始 logit，不再接 sigmoid。
    generator = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
    discriminator = nn.Sequential(
        nn.Linear(1, 16), nn.LeakyReLU(0.2), nn.Linear(16, 1)
    )
    go = torch.optim.Adam(generator.parameters(), lr=0.003)
    do = torch.optim.Adam(discriminator.parameters(), lr=0.003)
    criterion = nn.BCEWithLogitsLoss()
    for _ in range(120):
        discriminator.requires_grad_(True)
        go.zero_grad(set_to_none=True)
        do.zero_grad(set_to_none=True)
        # 更新判别器时阻断 fake 到生成器的梯度。
        real = 2 + 0.5 * torch.randn(64, 1)
        fake = generator(torch.randn(64, 2))
        dloss = criterion(
            discriminator(real), torch.ones_like(real)
        ) + criterion(discriminator(fake.detach()), torch.zeros_like(fake))
        dloss.backward()
        assert all(p.grad is None for p in generator.parameters())
        do.step()
        do.zero_grad(set_to_none=True)
        # 更新生成器时冻结 D 参数，但保留穿过 D 到输入的梯度。
        discriminator.requires_grad_(False)
        fake = generator(torch.randn(64, 2))
        gloss = criterion(discriminator(fake), torch.ones_like(fake))
        gloss.backward()
        assert generator[0].weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in discriminator.parameters())
        go.step()
    with torch.no_grad():
        samples = generator(torch.randn(1024, 2))
    assert torch.isfinite(samples).all()
    print(
        f"gan PASS: detached D update; gradient through frozen D to G; sample mean={samples.mean():.3f}, std={samples.std():.3f} (not a convergence test)"
    )


if __name__ == "__main__":
    main()
