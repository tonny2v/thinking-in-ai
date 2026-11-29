"""在互补信号上比较早期、后期与门控融合。"""

import torch
from torch import nn


class EarlyFusion(nn.Module):
    def __init__(self):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, a, b):
        """先拼接两路信号，再学习跨路非线性交互。"""
        return self.net(torch.cat([a, b], -1))


class LateFusion(nn.Module):
    def __init__(self):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.a, self.b = nn.Linear(2, 2), nn.Linear(2, 2)

    def forward(self, a, b):
        """两路各自打分后平均；这里的线性晚融合没有跨路乘积项。"""
        return (self.a(a) + self.b(b)) / 2


class GatedFusion(nn.Module):
    def __init__(self):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.a, self.b = nn.Linear(2, 16), nn.Linear(2, 16)
        self.gate = nn.Linear(4, 16)
        self.head = nn.Linear(16, 2)

    def forward(self, a, b):
        """逐隐藏坐标计算门控，再组合两路表示。"""
        gate = self.gate(torch.cat([a, b], -1)).sigmoid()
        return self.head(gate * self.a(a) + (1 - gate) * self.b(b))


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    # 两路首坐标共同决定标签，单路线性加分不足以表达。
    a, b = torch.randn(900, 2), torch.randn(900, 2)
    y = (a[:, 0] * b[:, 0] > 0).long()
    scores = {}
    # 在同一拆分上训练三种融合方式，再看保留样本。
    for name, model in [
        ("early", EarlyFusion()),
        ("late_linear", LateFusion()),
        ("gated", GatedFusion()),
    ]:
        opt = torch.optim.Adam(model.parameters(), lr=0.03)
        for _ in range(140):
            loss = nn.functional.cross_entropy(model(a[:600], b[:600]), y[:600])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            scores[name] = (
                (model(a[600:], b[600:]).argmax(-1) == y[600:])
                .float()
                .mean()
                .item()
            )
    assert scores["early"] > scores["late_linear"] + 0.15
    print(
        "classic_multimodal PASS: held-out complementary-task accuracy",
        {k: round(v, 4) for k, v in scores.items()},
    )


if __name__ == "__main__":
    main()
