"""Non-saturating GAN update paths on 1D data; no quality/convergence claim."""
import torch
from torch import nn


def main():
    torch.manual_seed(7)
    generator = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
    discriminator = nn.Sequential(nn.Linear(1, 16), nn.LeakyReLU(.2), nn.Linear(16, 1))
    go = torch.optim.Adam(generator.parameters(), lr=.003)
    do = torch.optim.Adam(discriminator.parameters(), lr=.003)
    criterion = nn.BCEWithLogitsLoss()
    for _ in range(120):
        discriminator.requires_grad_(True)
        go.zero_grad(set_to_none=True); do.zero_grad(set_to_none=True)
        real = 2 + .5*torch.randn(64, 1)
        fake = generator(torch.randn(64, 2))
        dloss = criterion(discriminator(real), torch.ones_like(real)) + criterion(discriminator(fake.detach()), torch.zeros_like(fake))
        dloss.backward()
        assert all(p.grad is None for p in generator.parameters())
        do.step()
        do.zero_grad(set_to_none=True)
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
    print(f'gan PASS: detached D update; gradient through frozen D to G; sample mean={samples.mean():.3f}, std={samples.std():.3f} (not a convergence test)')


if __name__ == '__main__':
    main()
