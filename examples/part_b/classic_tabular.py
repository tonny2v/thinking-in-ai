"""同一张表上的线性、MLP、树基线；字段注意力只检查梯度。"""

import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingClassifier


class FieldAttention(nn.Module):
    def __init__(self, fields=4, width=16):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.value = nn.Linear(1, width)
        self.field = nn.Parameter(torch.randn(fields, width) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        layer = nn.TransformerEncoderLayer(
            width, 2, 32, dropout=0.0, batch_first=True
        )
        self.layers = nn.TransformerEncoder(
            layer, 2, enable_nested_tensor=False
        )
        self.head = nn.Linear(width, 2)

    def forward(self, x):
        """把各字段编码为 token；CLS 汇集字段关系并输出类别 logits。"""
        tokens = self.value(x.unsqueeze(-1)) + self.field
        tokens = torch.cat([self.cls.expand(x.size(0), -1, -1), tokens], 1)
        return self.head(self.layers(tokens)[:, 0])


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    # 固定同一份表和拆分；预处理统计量只来自训练行。
    x = torch.randn(1000, 4)
    y = (x[:, 0] * x[:, 1] + 0.2 * x[:, 2] > 0).long()
    train, test = x[:700], x[700:]
    mean, scale = train.mean(0), train.std(0).clamp_min(1e-4)
    train, test = (train - mean) / scale, (test - mean) / scale
    accuracy = {}
    # 对线性与 MLP 使用相同数据，比较非线性交互。
    for name, model in [
        ("linear", nn.Linear(4, 2)),
        ("mlp", nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 2))),
    ]:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
        for _ in range(160):
            loss = nn.functional.cross_entropy(model(train), y[:700])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            accuracy[name] = (
                (model(test).argmax(-1) == y[700:]).float().mean().item()
            )
    # 树单独拟合；迭代次数不是与神经网络完全等价的计算预算。
    tree = HistGradientBoostingClassifier(
        max_iter=60, max_leaf_nodes=7, random_state=7
    )
    tree.fit(train.numpy(), y[:700].numpy())
    accuracy["tree"] = tree.score(test.numpy(), y[700:].numpy())
    assert accuracy["mlp"] > accuracy["linear"] + 0.15
    attention = FieldAttention()
    nn.functional.cross_entropy(attention(train[:16]), y[:16]).backward()
    assert attention.field.grad.abs().sum() > 0
    print(
        "classic_tabular PASS: held-out accuracy",
        {k: round(v, 4) for k, v in accuracy.items()},
        "; field-attention gradients (untrained)",
    )


if __name__ == "__main__":
    main()
