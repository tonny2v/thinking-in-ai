"""用可核对的均值、采样和 KL 理解潜变量；没有训练生成模型。"""

import torch


def main():
    torch.manual_seed(7)
    mu = torch.tensor([[1.0, -1.0]], requires_grad=True)
    logvar = torch.zeros(1, 2, requires_grad=True)
    # 均值相同不等于每次样本相同；随机性来自显式 epsilon。
    epsilon = torch.randn(128, 2)
    z = mu + (0.5 * logvar).exp() * epsilon
    assert not torch.equal(z[0], z[1])
    # 只对采样项求导：梯度必须穿过 z=μ+σ·ε 回到 μ 与 logvar。
    sample_loss = z.square().mean()
    g_mu, g_logvar = torch.autograd.grad(sample_loss, (mu, logvar), retain_graph=True)
    sigma = (0.5 * logvar).exp().detach()
    # 同一组 ε 下按链式法则手算：∂/∂μ 为各维 z 的均值，∂/∂logvar 为 z·ε 的均值乘 σ/2。
    torch.testing.assert_close(g_mu, z.detach().mean(0, keepdim=True))
    torch.testing.assert_close(g_logvar, (z.detach() * epsilon).mean(0, keepdim=True) * sigma / 2)
    kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum()
    torch.testing.assert_close(kl, torch.tensor(1.0))
    (sample_loss + kl).backward()
    # 总梯度 = 采样项梯度 + KL 的解析梯度（对 μ 为 μ，对 logvar 为 (σ²−1)/2，此处为 0）。
    torch.testing.assert_close(mu.grad, g_mu + mu.detach())
    torch.testing.assert_close(logvar.grad, g_logvar + 0.5 * (logvar.exp() - 1).detach())
    # 标准正态自身相对先验的 KL 为零。
    zero = torch.zeros_like(mu)
    torch.testing.assert_close(
        0.5 * (zero.square() + zero.exp() - 1 - zero).sum(), torch.tensor(0.0)
    )
    # 固定潜变量后，确定性解码器重复重建必须一致。
    decoder = torch.nn.Linear(2, 3).eval()
    with torch.no_grad():
        torch.testing.assert_close(decoder(mu), decoder(mu))
    dmu = ", ".join(f"{v:.3f}" for v in g_mu.squeeze().tolist())
    dlv = ", ".join(f"{v:.3f}" for v in g_logvar.squeeze().tolist())
    print(
        f"vae PASS: stochastic samples, sample-path gradients dmu=[{dmu}] dlogvar=[{dlv}], "
        "analytic KL, deterministic decoding"
    )


if __name__ == "__main__":
    main()
