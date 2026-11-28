"""HSTU-inspired SiLU aggregation and semantic-code decoding; NOT a HSTU replica."""
import torch
from torch import nn


class GatedHistory(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.qkvu = nn.Linear(width, 4 * width)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, width)

    def forward(self, x):
        q, k, v, u = self.qkvu(x).chunk(4, -1)
        score = (q @ k.transpose(-1, -2)) / q.size(-1) ** .5
        n = x.size(1)
        # Simplified relative-position bias; actual HSTU also models time.
        distance = (torch.arange(n, device=x.device)[:, None] - torch.arange(n, device=x.device)[None]).abs()
        weight = nn.functional.silu(score - .01 * distance)
        weight = weight.masked_fill(torch.ones(n, n, device=x.device, dtype=torch.bool).triu(1), 0)
        return x + self.out(self.norm(weight @ v) * nn.functional.silu(u))


def main():
    torch.manual_seed(7)
    items = nn.Embedding(24, 32)
    block = GatedHistory().eval()
    ids = torch.randint(1, 24, (4, 8))
    h = block(items(ids))
    changed = ids.clone(); changed[:, 4:] = 0
    torch.testing.assert_close(h[:, :4], block(items(changed))[:, :4])
    scores = h[:, :-1] @ items.weight.T
    loss = nn.functional.cross_entropy(scores.flatten(0, 1), ids[:, 1:].flatten())
    loss.backward()
    assert items.weight.grad.abs().sum() > 0
    # Residual quantization: each stage encodes what the previous stage missed.
    vectors = torch.randn(24, 8)
    codebooks = torch.randn(2, 4, 8)
    residual = vectors.clone(); codes = []
    for book in codebooks:
        code = torch.cdist(residual, book).argmin(-1)
        codes.append(code); residual = residual - book[code]
    codes = torch.stack(codes, 1)
    # Decode only catalog-valid prefixes. Collisions map to a candidate LIST.
    prefix = int(codes[0, 0])
    allowed = sorted(set(codes[codes[:, 0] == prefix, 1].tolist()))
    candidate_ids = (codes == codes[0]).all(-1).nonzero().flatten().tolist()
    assert 0 in candidate_ids and int(codes[0, 1]) in allowed
    print(f"recommendation PASS: causality; next-item gradient; valid semantic prefixes; collision candidates={candidate_ids}")


if __name__ == '__main__':
    main()
