"""Linear/MLP/tree baselines and a field-attention module on the SAME table."""
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingClassifier


class FieldAttention(nn.Module):
    def __init__(self, fields=4, width=16):
        super().__init__()
        self.value = nn.Linear(1, width)
        self.field = nn.Parameter(torch.randn(fields, width) * .02)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        layer = nn.TransformerEncoderLayer(width, 2, 32, dropout=0., batch_first=True)
        self.layers = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(width, 2)

    def forward(self, x):
        tokens = self.value(x.unsqueeze(-1)) + self.field
        tokens = torch.cat([self.cls.expand(x.size(0), -1, -1), tokens], 1)
        return self.head(self.layers(tokens)[:, 0])


def main():
    torch.manual_seed(7)
    x = torch.randn(1000, 4)
    y = (x[:, 0] * x[:, 1] + .2 * x[:, 2] > 0).long()
    train, test = x[:700], x[700:]
    mean, scale = train.mean(0), train.std(0).clamp_min(1e-4)
    train, test = (train-mean)/scale, (test-mean)/scale
    accuracy = {}
    for name, model in [('linear', nn.Linear(4, 2)),
                        ('mlp', nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 2)))]:
        optimizer = torch.optim.Adam(model.parameters(), lr=.03)
        for _ in range(160):
            loss = nn.functional.cross_entropy(model(train), y[:700])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        with torch.no_grad():
            accuracy[name] = (model(test).argmax(-1) == y[700:]).float().mean().item()
    tree = HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=7, random_state=7)
    tree.fit(train.numpy(), y[:700].numpy())
    accuracy['tree'] = tree.score(test.numpy(), y[700:].numpy())
    assert accuracy['mlp'] > accuracy['linear'] + .15
    attention = FieldAttention()
    nn.functional.cross_entropy(attention(train[:16]), y[:16]).backward()
    assert attention.field.grad.abs().sum() > 0
    print('classic_tabular PASS: held-out accuracy', {k: round(v, 4) for k,v in accuracy.items()},
          '; field-attention gradients (untrained)')


if __name__ == '__main__':
    main()
