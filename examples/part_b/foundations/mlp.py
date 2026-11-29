"""Train an MLP on XOR; inspect its hand-computable two-layer structure."""
import torch
from torch import nn


class XORModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2, 8)
        self.output = nn.Linear(8, 1)

    def forward(self, x):
        return self.output(torch.relu(self.hidden(x))).squeeze(-1)


def main():
    torch.manual_seed(7)
    x = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = torch.tensor([0., 1., 1., 0.])
    model = XORModel()
    opt = torch.optim.Adam(model.parameters(), lr=.03)
    for _ in range(400):
        model.train()
        logits = model(x)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    model.eval()
    with torch.inference_mode():
        probabilities = model(x).sigmoid()
    assert torch.equal((probabilities > .5).float(), y)
    # Two affine layers collapse if their intermediate nonlinearity is removed.
    a, b = nn.Linear(2, 5), nn.Linear(5, 1)
    composed = nn.functional.linear(x, b.weight @ a.weight, b.weight @ a.bias + b.bias)
    torch.testing.assert_close(b(a(x)), composed)
    print('mlp PASS: XOR probabilities', probabilities.tolist(), '; affine composition')


if __name__ == '__main__':
    main()
