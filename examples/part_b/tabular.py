"""带标签上下文的表格教学模型；不是 TabPFN 的完整复现。"""

import torch
from torch import nn


class ContextTable(nn.Module):
    def __init__(self, features=4, width=32):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.value = nn.Linear(1, width)
        self.field = nn.Parameter(torch.randn(features, width) * 0.02)
        self.feature_attention = nn.MultiheadAttention(
            width, 4, batch_first=True
        )
        self.label = nn.Embedding(3, width)  # 0/1 是类别，2 表示未知标签
        self.row_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))

    def forward(self, context_x, context_y, query_x):
        # 预处理只拟合上下文，不读取查询特征或答案。
        # 只用带标签上下文拟合尺度；查询不参与统计。
        """上下文带标签、查询不带标签；只读取上下文行，输出查询 logits。"""
        if context_x.size(1) == 0:
            raise ValueError("至少需要一行带标签的上下文")
        mean = context_x.mean(1, keepdim=True)
        # 单行无法估计样本标准差。以该行为中心，差值按原始特征单位计量。
        if context_x.size(1) == 1:
            scale = torch.ones_like(mean)
        else:
            scale = context_x.std(1, keepdim=True).clamp_min(1e-4)
        x = (torch.cat([context_x, query_x], 1) - mean) / scale
        b, rows, fields = x.shape
        # 先混合一行内部的字段，再形成每行表示。
        cells = self.value(x.unsqueeze(-1)) + self.field
        cells = cells.reshape(b * rows, fields, -1)
        cells, _ = self.feature_attention(
            cells, cells, cells, need_weights=False
        )
        row = cells.mean(1).reshape(b, rows, -1)
        # 上下文标签可读；查询只加入“未知”标记。
        labels = torch.cat(
            [
                context_y,
                torch.full(
                    query_x.shape[:2], 2, device=x.device, dtype=torch.long
                ),
            ],
            1,
        )
        row = row + self.label(labels)
        # 所有行只能读取上下文列，不能读取查询列。
        # MHA 的布尔 True 表示屏蔽，所有查询列均被屏蔽。
        mask = torch.zeros(rows, rows, device=x.device, dtype=torch.bool)
        mask[:, context_x.size(1) :] = True
        mixed, _ = self.row_attention(
            row, row, row, attn_mask=mask, need_weights=False
        )
        return self.head((row + mixed)[:, context_x.size(1) :])


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    model = ContextTable().eval()
    x, q = torch.randn(2, 12, 4), torch.randn(2, 3, 4)
    y = (x[..., 0] > 0).long()
    p = model(x, y, q)
    # 从一条已标注记录开始，也应为每个查询给出有限的分类分数。
    single = model(x[:, :1], y[:, :1], q)
    assert single.shape == p.shape and torch.isfinite(single).all()
    perm = torch.randperm(12)
    torch.testing.assert_close(
        p, model(x[:, perm], y[:, perm], q), atol=1e-6, rtol=1e-5
    )
    q2 = q.clone()
    q2[:, 1:] += 100
    torch.testing.assert_close(p[:, :1], model(x, y, q2)[:, :1])
    difference = (p - model(x, 1 - y, q)).abs().max().item()
    assert difference > 1e-5
    nn.functional.cross_entropy(
        p.flatten(0, 1), (q[..., 0] > 0).long().flatten()
    ).backward()
    assert model.label.weight.grad[:2].abs().sum() > 0
    print(
        f"tabular PASS: context permutation; query isolation; label sensitivity={difference:.4f}"
    )


if __name__ == "__main__":
    main()
