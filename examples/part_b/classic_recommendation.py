"""FM, two-tower retrieval, target-conditioned DIN and a causal SASRec sketch."""
import torch
from torch import nn


def fm_interaction(fields):
    return .5 * (fields.sum(1).square() - fields.square().sum(1)).sum(-1)


class TargetAttention(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(width*4, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, history, target):
        target = target[:, None].expand_as(history)
        feature = torch.cat([history, target, history-target, history*target], -1)
        weight = self.score(feature).squeeze(-1).softmax(-1)
        return (weight[..., None]*history).sum(1), weight


class SequenceRecommender(nn.Module):
    def __init__(self, catalog=24, width=16):
        super().__init__()
        self.items = nn.Embedding(catalog, width)
        self.position = nn.Embedding(16, width)
        layer = nn.TransformerEncoderLayer(width, 2, 32, dropout=0., batch_first=True)
        self.layers = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)

    def forward(self, ids):
        n = ids.size(1)
        x = self.items(ids) + self.position(torch.arange(n, device=ids.device))
        mask = torch.ones(n, n, dtype=torch.bool, device=ids.device).triu(1)
        return self.layers(x, mask=mask) @ self.items.weight.T


def main():
    torch.manual_seed(7)
    fields = torch.randn(4, 5, 16)
    explicit = sum((fields[:, i]*fields[:, j]).sum(-1) for i in range(5) for j in range(i+1, 5))
    torch.testing.assert_close(fm_interaction(fields), explicit)
    users, items = nn.Linear(6, 16), nn.Linear(8, 16)
    scores = users(torch.randn(4, 6)) @ items(torch.randn(4, 8)).T
    nn.functional.cross_entropy(scores, torch.arange(4)).backward()
    assert users.weight.grad.abs().sum() > 0 and items.weight.grad.abs().sum() > 0
    din = TargetAttention()
    history = torch.randn(4, 6, 16)
    _, a = din(history, torch.randn(4, 16))
    _, b = din(history, torch.randn(4, 16))
    assert (a-b).abs().max() > 1e-5
    model = SequenceRecommender().eval()
    ids = torch.randint(1, 24, (4, 8))
    changed = ids.clone(); changed[:, 4:] = 0
    output = model(ids)
    torch.testing.assert_close(output[:, :4], model(changed)[:, :4])
    nn.functional.cross_entropy(output[:, :-1].flatten(0, 1), ids[:, 1:].flatten()).backward()
    assert model.items.weight.grad.abs().sum() > 0
    print('classic_recommendation PASS: FM identity; two-tower gradients; target-sensitive DIN; SASRec causality/loss')


if __name__ == '__main__':
    main()
