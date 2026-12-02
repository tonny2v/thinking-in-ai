"""拉长延迟记忆任务并多种子重训：比较 nn.RNN 与 nn.GRU 的保留准确率。

数据生成与训练设置同 recurrent.py；只改序列长度（6、20、50）和种子（0–4）。2.8.3 节正文的数字来自这里。
"""

import torch
from torch import nn

torch.set_num_threads(2)


class LastStateReader(nn.Module):
    def __init__(self, cell):
        """cell 为 nn.RNN 或 nn.GRU；隐藏维 12，与 MemoryGRU 相同。"""
        super().__init__()
        self.rnn = cell(1, 12, batch_first=True)
        self.head = nn.Linear(12, 2)

    def forward(self, x):
        """输入为 [批次, 时间, 1]；用最后隐藏状态读出开头那一位信息。"""
        _, state = self.rnn(x)
        return self.head(state[-1])


def run(cell, length, seed):
    """按给定长度和种子重训一次，返回末尾 64 条保留样本上的准确率。"""
    torch.manual_seed(seed)
    x = 0.1 * torch.randn(320, length, 1)
    y = torch.randint(0, 2, (320,))
    x[:, 0, 0] = 2 * y.float() - 1
    model = LastStateReader(cell)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(100):
        loss = nn.functional.cross_entropy(model(x[:256]), y[:256])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return (model(x[256:]).argmax(-1) == y[256:]).float().mean().item()


def main():
    """逐长度、逐单元打印 5 个种子的准确率，并断言正文引用的结论。"""
    accs = {}
    for length in (6, 20, 50):
        for name, cell in (("RNN", nn.RNN), ("GRU", nn.GRU)):
            accs[name, length] = [run(cell, length, s) for s in range(5)]
            row = " ".join(f"{a:.3f}" for a in accs[name, length])
            print(length, name, row, f"mean={sum(accs[name, length]) / 5:.3f}")
    # 普通 RNN 在全部 15 次运行中都完全保留首位信息：六步任务不能说明门控必要。
    assert all(a == 1.0 for length in (6, 20, 50) for a in accs["RNN", length])
    # GRU 在长度 50 上并非每个种子都成功：门控不自动让训练更稳。
    assert min(accs["GRU", 50]) < 1.0
    print(
        "recurrent_length_sweep PASS: RNN 15/15 runs at 1.000; "
        f"GRU length-50 mean={sum(accs['GRU', 50]) / 5:.3f}"
    )


if __name__ == "__main__":
    main()
