"""Manual RNN unrolling and a GRU delayed-bit memory experiment."""
import torch
from torch import nn


class MemoryGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.GRU(1, 12, batch_first=True)
        self.head = nn.Linear(12, 2)

    def forward(self, x):
        _, state = self.rnn(x)
        return self.head(state[-1])


def main():
    torch.manual_seed(7)
    rnn = nn.RNN(2, 3, nonlinearity='tanh', batch_first=True)
    sequence = torch.randn(2, 4, 2)
    h = torch.zeros(2, 3); steps = []
    for t in range(4):
        h = torch.tanh(nn.functional.linear(sequence[:, t], rnn.weight_ih_l0, rnn.bias_ih_l0)
                       + nn.functional.linear(h, rnn.weight_hh_l0, rnn.bias_hh_l0))
        steps.append(h)
    torch.testing.assert_close(rnn(sequence)[0], torch.stack(steps, 1))
    x = .1*torch.randn(320, 6, 1)
    y = torch.randint(0, 2, (320,))
    x[:, 0, 0] = 2*y.float()-1
    model = MemoryGRU()
    opt = torch.optim.Adam(model.parameters(), lr=.02)
    for _ in range(100):
        loss = nn.functional.cross_entropy(model(x[:256]), y[:256])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        accuracy = (model(x[256:]).argmax(-1) == y[256:]).float().mean().item()
    assert accuracy > .9
    changed = sequence.clone(); changed[:, 2:] += 99
    torch.testing.assert_close(rnn(sequence)[0][:, :2], rnn(changed)[0][:, :2])
    print(f'recurrent PASS: manual unroll; future isolation; delayed-bit accuracy={accuracy:.4f}')


if __name__ == '__main__':
    main()
