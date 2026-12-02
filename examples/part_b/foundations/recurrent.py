"""手动展开 RNN，再用 GRU 记住序列开头的一位信息。"""

import torch
from torch import nn


class MemoryGRU(nn.Module):
    def __init__(self):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        # GRU 与 nn.RNN 一样沿时间复用同一组参数；本例只训练它，手算对照见 main 中的 nn.RNN。
        self.rnn = nn.GRU(1, 12, batch_first=True)
        self.head = nn.Linear(12, 2)

    def forward(self, x):
        """输入为 [批次, 时间, 1]；用最后隐藏状态读出开头那一位信息。"""
        _, state = self.rnn(x)
        return self.head(state[-1])


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    rnn = nn.RNN(2, 3, nonlinearity="tanh", batch_first=True)
    sequence = torch.randn(2, 4, 2)
    h = torch.zeros(2, 3)
    steps = []
    for t in range(4):
        h = torch.tanh(
            nn.functional.linear(
                sequence[:, t], rnn.weight_ih_l0, rnn.bias_ih_l0
            )
            + nn.functional.linear(h, rnn.weight_hh_l0, rnn.bias_hh_l0)
        )
        steps.append(h)
    torch.testing.assert_close(rnn(sequence)[0], torch.stack(steps, 1))
    # 首时刻放入目标符号，后续是小噪声，检查状态能否保留信息。
    x = 0.1 * torch.randn(320, 6, 1)
    y = torch.randint(0, 2, (320,))
    x[:, 0, 0] = 2 * y.float() - 1
    model = MemoryGRU()
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    # 训练只使用前 256 条，末尾 64 条保留用于检查。
    for _ in range(100):
        loss = nn.functional.cross_entropy(model(x[:256]), y[:256])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        accuracy = (model(x[256:]).argmax(-1) == y[256:]).float().mean().item()
    assert accuracy > 0.9
    changed = sequence.clone()
    changed[:, 2:] += 99
    torch.testing.assert_close(rnn(sequence)[0][:, :2], rnn(changed)[0][:, :2])
    print(
        f"recurrent PASS: manual unroll; future isolation; delayed-bit accuracy={accuracy:.4f}"
    )


if __name__ == "__main__":
    main()
