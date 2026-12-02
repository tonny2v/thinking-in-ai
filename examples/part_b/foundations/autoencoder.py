"""训练低维瓶颈重建，并检查 VAE 的重参数化与 KL 梯度。"""

import torch
from torch import nn


class Autoencoder(nn.Module):
    def __init__(self):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.encoder, self.decoder = nn.Linear(3, 1), nn.Linear(1, 3)

    def forward(self, x):
        """把 [批次, 3] 压成 [批次, 1]，再重建为三个坐标。"""
        return self.decoder(self.encoder(x))


class VAE(nn.Module):
    def __init__(self):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(3, 12), nn.ReLU())
        self.mu, self.logvar = nn.Linear(12, 2), nn.Linear(12, 2)
        self.decoder = nn.Linear(2, 3)

    def forward(self, x):
        """输出重建与批次平均 KL；噪声通过重参数化参与可微计算。"""
        h = self.encoder(x)
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(-1).mean()
        return self.decoder(z), kl


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    # 三维观测主要来自一个标量，因此数据靠近一条直线。
    z = torch.randn(320, 1)
    x = z @ torch.tensor([[1.0, 2.0, -1.0]]) + 0.02 * torch.randn(320, 3)
    model = Autoencoder()
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    # 只训练普通自编码器；验证样本不参与参数更新。
    for _ in range(250):
        loss = nn.functional.mse_loss(model(x[:256]), x[:256])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        error = nn.functional.mse_loss(model(x[256:]), x[256:]).item()
        # 秩 1 PCA 是线性自编码器在训练集平方损失上的全局最优；这里只作保留集参照。
        mean = x[:256].mean(0)
        pc1 = torch.linalg.svd(x[:256] - mean, full_matrices=False).Vh[0]
        pca = mean + ((x[256:] - mean) @ pc1)[:, None] * pc1
        pca_error = nn.functional.mse_loss(pca, x[256:]).item()
    assert error < 0.01 and error < 3 * pca_error
    # VAE 分支只检查重参数化和 KL 的求导，不宣称训练完成。
    vae = VAE()
    reconstructed, kl = vae(x[:16])
    rec_loss = nn.functional.mse_loss(reconstructed, x[:16])
    # 只对重建项求导：KL 自身也给 logvar 梯度，不能证明采样路径可导。
    grads = torch.autograd.grad(
        rec_loss, (vae.mu.weight, vae.logvar.weight), retain_graph=True, allow_unused=True
    )
    assert all(g is not None and g.abs().sum() > 0 for g in grads)
    (rec_loss + 0.01 * kl).backward()
    assert kl >= 0
    print(
        f"autoencoder PASS: 3->1->3 reconstruction MSE={error:.5f} (rank-1 PCA {pca_error:.5f}); VAE reparameterization/KL gradients (untrained)"
    )

if __name__ == "__main__":
    main()
