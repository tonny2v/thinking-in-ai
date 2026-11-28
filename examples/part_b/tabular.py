"""A context-conditioned table model; mechanism demo, NOT a TabPFN replica."""
import torch
from torch import nn


class ContextTable(nn.Module):
    def __init__(self, features=4, width=32):
        super().__init__()
        self.value = nn.Linear(1, width)
        self.field = nn.Parameter(torch.randn(features, width) * 0.02)
        self.feature_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.label = nn.Embedding(3, width)  # classes 0/1; 2 means unknown
        self.row_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))

    def forward(self, context_x, context_y, query_x):
        # Fit preprocessing on context ONLY, never on query labels/features.
        mean = context_x.mean(1, keepdim=True)
        scale = context_x.std(1, keepdim=True).clamp_min(1e-4)
        x = (torch.cat([context_x, query_x], 1) - mean) / scale
        b, rows, fields = x.shape
        cells = self.value(x.unsqueeze(-1)) + self.field
        cells = cells.reshape(b * rows, fields, -1)
        cells, _ = self.feature_attention(cells, cells, cells, need_weights=False)
        row = cells.mean(1).reshape(b, rows, -1)
        labels = torch.cat([context_y, torch.full(
            query_x.shape[:2], 2, device=x.device, dtype=torch.long)], 1)
        row = row + self.label(labels)
        # All rows may read context rows; no row may read query rows.
        mask = torch.zeros(rows, rows, device=x.device, dtype=torch.bool)
        mask[:, context_x.size(1):] = True
        mixed, _ = self.row_attention(row, row, row, attn_mask=mask, need_weights=False)
        return self.head((row + mixed)[:, context_x.size(1):])


def main():
    torch.manual_seed(7)
    model = ContextTable().eval()
    x, q = torch.randn(2, 12, 4), torch.randn(2, 3, 4)
    y = (x[..., 0] > 0).long()
    p = model(x, y, q)
    perm = torch.randperm(12)
    torch.testing.assert_close(p, model(x[:, perm], y[:, perm], q), atol=1e-6, rtol=1e-5)
    q2 = q.clone(); q2[:, 1:] += 100
    torch.testing.assert_close(p[:, :1], model(x, y, q2)[:, :1])
    difference = (p - model(x, 1 - y, q)).abs().max().item()
    assert difference > 1e-5
    nn.functional.cross_entropy(p.flatten(0, 1), (q[..., 0] > 0).long().flatten()).backward()
    assert model.label.weight.grad.abs().sum() > 0
    print(f"tabular PASS: context permutation; query isolation; label sensitivity={difference:.4f}")


if __name__ == '__main__':
    main()
