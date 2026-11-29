"""验证 FM、双塔、目标注意力与因果序列推荐的核心机制。"""

import torch
from torch import nn


def fm_interaction(fields):
    """沿字段轴计算 FM 二阶交互；输入为批次×字段×隐维。"""
    return 0.5 * (fields.sum(1).square() - fields.square().sum(1)).sum(-1)


class TargetAttention(nn.Module):
    def __init__(self, width=16):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(width * 4, 16), nn.ReLU(), nn.Linear(16, 1)
        )

    def forward(self, history, target):
        """候选决定历史行为的权重；返回加权兴趣与可检查的注意力比例。"""
        target = target[:, None].expand_as(history)
        feature = torch.cat(
            [history, target, history - target, history * target], -1
        )
        weight = self.score(feature).squeeze(-1).softmax(-1)
        return (weight[..., None] * history).sum(1), weight


class SequenceRecommender(nn.Module):
    def __init__(self, catalog=24, width=16):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.items = nn.Embedding(catalog, width)
        self.position = nn.Embedding(16, width)
        layer = nn.TransformerEncoderLayer(
            width, 2, 32, dropout=0.0, batch_first=True
        )
        self.layers = nn.TransformerEncoder(
            layer, 2, enable_nested_tensor=False
        )

    def forward(self, ids):
        """只读取当前位置和过去，用历史状态匹配整个小目录。"""
        n = ids.size(1)
        x = self.items(ids) + self.position(torch.arange(n, device=ids.device))
        mask = torch.ones(n, n, dtype=torch.bool, device=ids.device).triu(1)
        return self.layers(x, mask=mask) @ self.items.weight.T


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    # 比较 FM 的快速恒等式与逐对内积，确认计算同一件事。
    fields = torch.randn(4, 5, 16)
    explicit = sum(
        (fields[:, i] * fields[:, j]).sum(-1)
        for i in range(5)
        for j in range(i + 1, 5)
    )
    torch.testing.assert_close(fm_interaction(fields), explicit)
    # 双塔分别编码用户和物品，用批内对角配对监督。
    users, items = nn.Linear(6, 16), nn.Linear(8, 16)
    scores = users(torch.randn(4, 6)) @ items(torch.randn(4, 8)).T
    nn.functional.cross_entropy(scores, torch.arange(4)).backward()
    assert (
        users.weight.grad.abs().sum() > 0 and items.weight.grad.abs().sum() > 0
    )
    # 换候选后历史权重应改变，检查目标条件化确实存在。
    din = TargetAttention()
    history = torch.randn(4, 6, 16)
    _, a = din(history, torch.randn(4, 16))
    _, b = din(history, torch.randn(4, 16))
    assert (a - b).abs().max() > 1e-5
    # 用因果序列状态预测下一物品；例子不含 padding。
    model = SequenceRecommender().eval()
    ids = torch.randint(1, 24, (4, 8))
    changed = ids.clone()
    changed[:, 4:] = 0
    output = model(ids)
    torch.testing.assert_close(output[:, :4], model(changed)[:, :4])
    nn.functional.cross_entropy(
        output[:, :-1].flatten(0, 1), ids[:, 1:].flatten()
    ).backward()
    assert model.items.weight.grad.abs().sum() > 0
    print(
        "classic_recommendation PASS: FM identity; two-tower gradients; target-sensitive DIN; SASRec causality/loss"
    )


if __name__ == "__main__":
    main()
