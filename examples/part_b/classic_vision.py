"""Train a small CNN and ResNet on synthetic stripes; freeze for a head update."""
import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, channels=8):
        super().__init__()
        self.branch = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
                                    nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x):
        return torch.relu(x + self.branch(x))


class StripeClassifier(nn.Module):
    def __init__(self, residual=False):
        super().__init__()
        middle = ResidualBlock() if residual else nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.ReLU())
        self.features = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), middle,
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(8, 2)

    def forward(self, x):
        return self.head(self.features(x))


def main():
    torch.manual_seed(7)
    y = torch.randint(0, 2, (240,))
    horizontal = (torch.arange(12) % 2).float()[None, :, None].expand(1, 12, 12)
    vertical = horizontal.transpose(-1, -2)
    image = torch.stack([horizontal if k == 0 else vertical for k in y])
    image += .15 * torch.randn_like(image)
    scores = {}
    for name, model in [('cnn', StripeClassifier()), ('resnet', StripeClassifier(True))]:
        opt = torch.optim.Adam(model.parameters(), lr=.02)
        for _ in range(50):
            loss = nn.functional.cross_entropy(model(image[:160]), y[:160])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            scores[name] = (model(image[160:]).argmax(-1) == y[160:]).float().mean().item()
        assert scores[name] > .9
        model.zero_grad(set_to_none=True)
        model.features.requires_grad_(False)
        nn.functional.cross_entropy(model(image[:16]), y[:16]).backward()
        assert model.head.weight.grad is not None
        assert all(p.grad is None for p in model.features.parameters())
    block = ResidualBlock()
    for p in block.branch.parameters():
        nn.init.zeros_(p)
    positive = torch.rand(2, 8, 5, 5)
    torch.testing.assert_close(block(positive), positive)
    print('classic_vision PASS: held-out stripe accuracy', scores, '; residual shortcut; frozen-feature gradients')


if __name__ == '__main__':
    main()
