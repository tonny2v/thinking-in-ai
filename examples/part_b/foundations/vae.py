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
    kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum()
    torch.testing.assert_close(kl, torch.tensor(1.0))
    (z.square().mean() + kl).backward()
    assert mu.grad is not None and logvar.grad is not None
    # 标准正态自身相对先验的 KL 为零。
    zero = torch.zeros_like(mu)
    torch.testing.assert_close(
        0.5 * (zero.square() + zero.exp() - 1 - zero).sum(), torch.tensor(0.0)
    )
    # 固定潜变量后，确定性解码器重复重建必须一致。
    decoder = torch.nn.Linear(2, 3).eval()
    with torch.no_grad():
        torch.testing.assert_close(decoder(mu), decoder(mu))
    print(
        "vae PASS: stochastic samples, analytic KL, reparameterized gradients, deterministic decoding"
    )


if __name__ == "__main__":
    main()
