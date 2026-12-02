"""把 gan.py 的一维 GAN 继续训练到 3000 轮，记录生成分布与评估损失。

评估集用独立的 torch.Generator，不消耗训练随机数，所以前 120 轮与 gan.py 一致。
输出 CSV（step, mean, std, eval_L_D, eval_L_G）与 10 个种子的最终标准差。
较慢（11 次 3000 轮），不加入 run_all。
"""

import math

import torch
from torch import nn


def eval_set():
    """固定的评估噪声（种子 123）与评估真样本（种子 456），各 4096 个。"""
    noise = torch.randn(4096, 2, generator=torch.Generator().manual_seed(123))
    real = 2 + 0.5 * torch.randn(4096, 1, generator=torch.Generator().manual_seed(456))
    return noise, real


def evaluate(generator, discriminator, criterion, noise, real):
    """在评估集上计算生成统计量、两项损失与 D 给出的平均概率。"""
    with torch.no_grad():
        fake = generator(noise)
        logit_real, logit_fake = discriminator(real), discriminator(fake)
        loss_d = criterion(logit_real, torch.ones_like(real)) + criterion(
            logit_fake, torch.zeros_like(fake)
        )
        loss_g = criterion(logit_fake, torch.ones_like(fake))
    return {
        "mean": fake.mean().item(),
        "std": fake.std().item(),
        "L_D": loss_d.item(),
        "L_G": loss_g.item(),
        "D_real": torch.sigmoid(logit_real).mean().item(),
        "D_fake": torch.sigmoid(logit_fake).mean().item(),
        "q05": fake.quantile(0.05).item(),
        "q95": fake.quantile(0.95).item(),
    }


def run(seed=7, steps=3000, every=100):
    """与 gan.py 相同的模型、优化器与交替更新，只把轮数延长。"""
    torch.manual_seed(seed)
    generator = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
    discriminator = nn.Sequential(
        nn.Linear(1, 16), nn.LeakyReLU(0.2), nn.Linear(16, 1)
    )
    go = torch.optim.Adam(generator.parameters(), lr=0.003)
    do = torch.optim.Adam(discriminator.parameters(), lr=0.003)
    criterion = nn.BCEWithLogitsLoss()
    noise, real_eval = eval_set()
    rows, at120 = [(0, evaluate(generator, discriminator, criterion, noise, real_eval))], None
    for step in range(1, steps + 1):
        discriminator.requires_grad_(True)
        go.zero_grad(set_to_none=True)
        do.zero_grad(set_to_none=True)
        real = 2 + 0.5 * torch.randn(64, 1)
        fake = generator(torch.randn(64, 2))
        dloss = criterion(
            discriminator(real), torch.ones_like(real)
        ) + criterion(discriminator(fake.detach()), torch.zeros_like(fake))
        dloss.backward()
        do.step()
        do.zero_grad(set_to_none=True)
        discriminator.requires_grad_(False)
        fake = generator(torch.randn(64, 2))
        criterion(discriminator(fake), torch.ones_like(fake)).backward()
        go.step()
        if step == 120:
            # 复现 gan.py 第 120 轮的输出，但不改变后续训练随机数。
            with torch.random.fork_rng(), torch.no_grad():
                samples = generator(torch.randn(1024, 2))
            at120 = (samples.mean().item(), samples.std().item())
        if step % every == 0:
            rows.append((step, evaluate(generator, discriminator, criterion, noise, real_eval)))
    return rows, at120


def main():
    """输出种子 7 的轨迹 CSV、第 2500 轮细节和 10 个种子的最终标准差。"""
    torch.set_num_threads(1)
    rows, at120 = run(seed=7)
    assert abs(at120[0] - 3.727) < 5e-4 and abs(at120[1] - 1.000) < 5e-4
    print(f"seed 7 step 120 (gan.py output): mean={at120[0]:.3f}, std={at120[1]:.3f}")
    print("step,mean,std,eval_L_D,eval_L_G")
    for step, r in rows:
        print(f"{step},{r['mean']:.3f},{r['std']:.3f},{r['L_D']:.3f},{r['L_G']:.3f}")
    r = dict(rows)[2500]
    # 反例：损失贴着均衡值、D 对真假都给约 0.5，生成标准差却不到目标 0.5 的四分之一。
    assert abs(r["L_D"] - 2 * math.log(2)) < 0.01 and abs(r["L_G"] - math.log(2)) < 0.01
    assert abs(r["D_real"] - 0.5) < 0.01 and abs(r["D_fake"] - 0.5) < 0.01
    assert r["std"] < 0.125
    print(
        f"step 2500: D(real)={r['D_real']:.3f}, D(fake)={r['D_fake']:.3f}, "
        f"q05={r['q05']:.3f}, q95={r['q95']:.3f}; 2ln2={2 * math.log(2):.3f}, ln2={math.log(2):.3f}"
    )
    finals = [run(seed=s)[0][-1][1]["std"] for s in range(10)]
    print("seeds 0-9 std at 3000: " + ",".join(f"{v:.2f}" for v in finals))
    assert all(v < 0.5 for v in finals)
    print("gan_trajectory PASS (teaching setup; not a convergence claim)")


if __name__ == "__main__":
    main()
