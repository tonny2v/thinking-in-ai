"""Read explicit attention weights, compare SDPA, and verify a causal mask."""
import math
import torch
from torch.nn import functional as F


def main():
    torch.manual_seed(7)
    q, k, v = [torch.randn(2, 2, 4, 3, requires_grad=True) for _ in range(3)]
    allowed = torch.ones(4, 4, dtype=torch.bool).tril()
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(3)
    weights = scores.masked_fill(~allowed, float('-inf')).softmax(-1)
    output = weights @ v
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 2, 4))
    torch.testing.assert_close(output, F.scaled_dot_product_attention(q, k, v, attn_mask=allowed))
    # In SDPA boolean True means allowed. MHA boolean attn_mask uses the opposite convention.
    changed = v.detach().clone(); changed[:, :, 2:] += 100
    torch.testing.assert_close(output[:, :, :2], F.scaled_dot_product_attention(q, k, changed, attn_mask=allowed)[:, :, :2])
    output.square().mean().backward()
    assert all(t.grad.abs().sum() > 0 for t in [q, k, v])
    print('first-head causal weights =', weights[0, 0].detach().tolist())
    print('attention PASS: normalized rows; explicit=SDPA; mask semantics; future isolation; Q/K/V gradients')


if __name__ == '__main__':
    main()
