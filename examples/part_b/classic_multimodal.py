"""Early/late/gated fusion on complementary synthetic modalities."""
import torch
from torch import nn


class EarlyFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, a, b):
        return self.net(torch.cat([a, b], -1))


class LateFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(2, 2), nn.Linear(2, 2)

    def forward(self, a, b):
        return (self.a(a) + self.b(b)) / 2


class GatedFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(2, 16), nn.Linear(2, 16)
        self.gate = nn.Linear(4, 16)
        self.head = nn.Linear(16, 2)

    def forward(self, a, b):
        gate = self.gate(torch.cat([a,b], -1)).sigmoid()
        return self.head(gate*self.a(a) + (1-gate)*self.b(b))


def main():
    torch.manual_seed(7)
    a, b = torch.randn(900, 2), torch.randn(900, 2)
    y = (a[:, 0]*b[:, 0] > 0).long()
    scores = {}
    for name, model in [('early', EarlyFusion()), ('late_linear', LateFusion()), ('gated', GatedFusion())]:
        opt = torch.optim.Adam(model.parameters(), lr=.03)
        for _ in range(140):
            loss = nn.functional.cross_entropy(model(a[:600],b[:600]), y[:600])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            scores[name] = (model(a[600:],b[600:]).argmax(-1) == y[600:]).float().mean().item()
    assert scores['early'] > scores['late_linear'] + .15
    print('classic_multimodal PASS: held-out complementary-task accuracy', {k:round(v,4) for k,v in scores.items()})


if __name__ == '__main__':
    main()
