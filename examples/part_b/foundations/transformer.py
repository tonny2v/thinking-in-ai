"""A readable pre-norm causal decoder, trained on a tiny synthetic grammar."""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, 3, dropout=0., batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(width, 48), nn.GELU(), nn.Linear(48, width))

    def forward(self, x):
        mask = torch.ones(x.size(1), x.size(1), dtype=torch.bool, device=x.device).triu(1)
        h = self.norm1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.ffn(self.norm2(x))


class TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token, self.position = nn.Embedding(6, 24), nn.Embedding(32, 24)
        self.blocks = nn.Sequential(Block(), Block())
        self.final = nn.Sequential(nn.LayerNorm(24), nn.Linear(24, 6))

    def forward(self, ids):
        x = self.token(ids) + self.position(torch.arange(ids.size(1), device=ids.device))
        return self.final(self.blocks(x))


def main():
    torch.manual_seed(7)
    model = TinyDecoder()
    windows = torch.tensor([1, 2, 3, 1, 2, 4]*140).unfold(0, 13, 1)
    # Consecutive windows include all six starting phases of the grammar.
    # A stride of 4 would omit odd phases and change the evaluation task.
    train, test = windows[:120], windows[650:]
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    def nll(ids):
        # This handwritten decoder does NOT shift labels inside forward.
        return nn.functional.cross_entropy(model(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
    before = nll(test).item()
    for _ in range(100):
        loss = nll(train)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        after = nll(test).item()
        ids = test[:2, :-1]
        altered = ids.clone(); altered[:, 5:] = 5
        torch.testing.assert_close(model(ids)[:, :5], model(altered)[:, :5])
    assert after < before/2
    print(f'transformer PASS: pre-norm causal decoder; shifted loss; future isolation; synthetic NLL {before:.4f}->{after:.4f}')


if __name__ == '__main__':
    main()
