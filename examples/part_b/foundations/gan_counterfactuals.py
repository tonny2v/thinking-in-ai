"""一维 GAN 的三个反事实：去掉 detach、去掉冻结、对 D 前向套 no_grad。

沿用 gan.py 的种子、模型与超参数；检查梯度路径与它对 Adam 更新的影响，
不评价生成质量。
"""

import torch
from torch import nn


def build():
    """按 gan.py 的顺序构建模型与优化器，保证随机数消耗一致。"""
    torch.manual_seed(7)
    generator = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
    discriminator = nn.Sequential(
        nn.Linear(1, 16), nn.LeakyReLU(0.2), nn.Linear(16, 1)
    )
    go = torch.optim.Adam(generator.parameters(), lr=0.003)
    do = torch.optim.Adam(discriminator.parameters(), lr=0.003)
    return generator, discriminator, go, do, nn.BCEWithLogitsLoss()


def train(freeze=True, detach=True, steps=120):
    """与 gan.py 相同的交替训练；freeze=False 时 G 步不冻结 D 参数，
    detach=False 时 D 步不切断 fake，D 损失的梯度留在 G 的 .grad 里被 go.step() 使用。
    另返回首轮 go.step() 带来的 G 参数增量。"""
    generator, discriminator, go, do, criterion = build()
    start = torch.cat([p.detach().reshape(-1).clone() for p in generator.parameters()])
    first_update = None
    for step in range(steps):
        discriminator.requires_grad_(True)
        go.zero_grad(set_to_none=True)
        do.zero_grad(set_to_none=True)
        real = 2 + 0.5 * torch.randn(64, 1)
        fake = generator(torch.randn(64, 2))
        dloss = criterion(
            discriminator(real), torch.ones_like(real)
        ) + criterion(
            discriminator(fake.detach() if detach else fake), torch.zeros_like(fake)
        )
        dloss.backward()
        do.step()
        do.zero_grad(set_to_none=True)
        if freeze:
            discriminator.requires_grad_(False)
        fake = generator(torch.randn(64, 2))
        gloss = criterion(discriminator(fake), torch.ones_like(fake))
        gloss.backward()
        go.step()
        if step == 0:
            now = torch.cat([p.detach().reshape(-1) for p in generator.parameters()])
            first_update = now - start
    with torch.no_grad():
        samples = generator(torch.randn(1024, 2))
    params = [p.detach().clone() for p in generator.parameters()]
    return params, samples, first_update


def flat_grad(module):
    """把模块各参数的 .grad 拼成一个向量。"""
    return torch.cat([p.grad.reshape(-1) for p in module.parameters()])


def leak_first_step():
    """首轮 D 步不 detach：D 损失写进 G 的梯度与随后 G 损失梯度的关系。"""
    generator, discriminator, go, do, criterion = build()
    real = 2 + 0.5 * torch.randn(64, 1)
    fake = generator(torch.randn(64, 2))
    dloss = criterion(
        discriminator(real), torch.ones_like(real)
    ) + criterion(discriminator(fake), torch.zeros_like(fake))
    dloss.backward()
    leak = flat_grad(generator).clone()
    do.step()
    do.zero_grad(set_to_none=True)
    go.zero_grad(set_to_none=True)
    discriminator.requires_grad_(False)
    fake = generator(torch.randn(64, 2))
    criterion(discriminator(fake), torch.ones_like(fake)).backward()
    g = flat_grad(generator)
    cos = torch.dot(leak, g) / (leak.norm() * g.norm())
    ratio = (leak + g).norm() / g.norm()
    return leak.norm().item(), g.norm().item(), cos.item(), ratio.item()


def no_grad_forward():
    """对 D 前向套 no_grad：L_G 没有计算图，backward 报错。"""
    generator, discriminator, _, _, criterion = build()
    fake = generator(torch.randn(64, 2))
    with torch.no_grad():
        logits = discriminator(fake)
    gloss = criterion(logits, torch.ones_like(logits))
    try:
        gloss.backward()
    except RuntimeError as error:
        return type(error).__name__
    return None


def main():
    """运行三个反事实并断言结论。"""
    torch.set_num_threads(1)
    base_params, base_samples, base_update = train(freeze=True)
    free_params, free_samples, _ = train(freeze=False)
    same = all(torch.equal(a, b) for a, b in zip(base_params, free_params))
    assert same and torch.equal(base_samples, free_samples)
    leak_norm, g_norm, cos, ratio = leak_first_step()
    assert cos < -0.9 and ratio < 0.2
    # Adam 首步按坐标归一化：梯度只剩约 13%，步长却几乎不变，方向被残差主导。
    _, leak_samples, leak_update = train(detach=False)
    norm_ratio = leak_update.norm() / base_update.norm()
    update_cos = torch.dot(leak_update, base_update) / (
        leak_update.norm() * base_update.norm()
    )
    flipped = (leak_update.sign() * base_update.sign() < 0).float().mean()
    assert abs(norm_ratio - 1) < 0.01 and update_cos < 0.5 and flipped > 0.25
    assert abs(leak_samples.mean() - base_samples.mean()) > 1  # 120 轮后结果明显偏离原脚本
    error = no_grad_forward()
    assert error == "RuntimeError"
    print(
        f"baseline mean={base_samples.mean():.6f}, std={base_samples.std():.6f}; "
        f"no-freeze identical G params: {same}"
    )
    print(
        f"no-detach first step: |leak|={leak_norm:.4f}, |g|={g_norm:.4f}, "
        f"cos={cos:.4f}, |leak+g|/|g|={ratio:.3f}"
    )
    print(
        f"no-detach Adam first update: |dG|={leak_update.norm():.4f} "
        f"(correct {base_update.norm():.4f}), cos={update_cos:.2f}, "
        f"sign flips={flipped:.0%}; after 120 steps mean={leak_samples.mean():.2f}, "
        f"std={leak_samples.std():.2f}"
    )
    print(f"no_grad around D: backward raises {error}")
    print("gan_counterfactuals PASS (teaching setup: seed 7, CPU)")


if __name__ == "__main__":
    main()
