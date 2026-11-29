"""A trained linear bottleneck and an untrained VAE gradient demonstration."""
import torch
from torch import nn


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.decoder = nn.Linear(3, 1), nn.Linear(1, 3)

    def forward(self, x):
        return self.decoder(self.encoder(x))


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(3, 12), nn.ReLU())
        self.mu, self.logvar = nn.Linear(12, 2), nn.Linear(12, 2)
        self.decoder = nn.Linear(2, 3)

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + torch.exp(.5*logvar)*torch.randn_like(mu)
        kl = .5*(mu.square()+logvar.exp()-1-logvar).sum(-1).mean()
        return self.decoder(z), kl


def main():
    torch.manual_seed(7)
    z = torch.randn(320, 1)
    x = z @ torch.tensor([[1., 2., -1.]]) + .02*torch.randn(320, 3)
    model = Autoencoder()
    opt = torch.optim.Adam(model.parameters(), lr=.03)
    for _ in range(250):
        loss = nn.functional.mse_loss(model(x[:256]), x[:256])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    with torch.no_grad():
        error = nn.functional.mse_loss(model(x[256:]), x[256:]).item()
    assert error < .01
    vae = VAE()
    reconstructed, kl = vae(x[:16])
    (nn.functional.mse_loss(reconstructed, x[:16]) + .01*kl).backward()
    assert kl >= 0 and vae.logvar.weight.grad.abs().sum() > 0
    print(f'autoencoder PASS: 3->1->3 reconstruction MSE={error:.5f}; VAE reparameterization/KL gradients (untrained)')


if __name__ == '__main__':
    main()
