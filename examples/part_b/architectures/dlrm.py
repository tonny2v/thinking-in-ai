"""DLRM 的底部 MLP、稀疏袋、点积交互和顶部 MLP。"""

import torch
from torch import nn
from torch.nn import functional as F


def interaction(fields):
    # fields: [批次, 字段, 嵌入维]。取严格下三角，避免重复与自交互。
    gram = fields @ fields.transpose(-1, -2)
    i, j = torch.tril_indices(
        fields.size(1), fields.size(1), offset=-1, device=fields.device
    )
    return gram[:, i, j]


class TinyDLRM(nn.Module):
    def __init__(self, num_features, cardinalities, width):
        super().__init__()
        self.bottom = nn.Sequential(
            nn.Linear(num_features, 8), nn.ReLU(), nn.Linear(8, width)
        )
        self.tables = nn.ModuleList(
            nn.EmbeddingBag(size, width, mode="sum", include_last_offset=True)
            for size in cardinalities
        )
        count = 1 + len(cardinalities)
        self.top = nn.Sequential(
            nn.Linear(width + count * (count - 1) // 2, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, numeric, bags):
        dense = self.bottom(numeric)
        sparse = [
            table(ids, offsets)
            for table, (ids, offsets) in zip(self.tables, bags)
        ]
        fields = torch.stack([dense, *sparse], dim=1)
        # 保留底部 MLP 的向量，附上各对字段的点积。
        return self.top(
            torch.cat([dense, interaction(fields)], dim=-1)
        ).squeeze(-1)


def main():
    torch.manual_seed(7)
    # 手算：三个向量的下三角依次为 3、8、0。
    fields = torch.tensor([[[1.0, 2.0], [3.0, 0.0], [0.0, 4.0]]])
    torch.testing.assert_close(
        interaction(fields), torch.tensor([[3.0, 8.0, 0.0]])
    )

    model = TinyDLRM(2, (5, 7), width=4)
    numeric = torch.tensor([[0.3, 1.0], [-0.2, 0.5]])
    # 第一张表：第一行查两个 ID，第二行查一个 ID。
    # 第二张表：第二行没有对应的 ID，重复 offset 表示空袋。
    bags = [
        (torch.tensor([1, 3, 2]), torch.tensor([0, 2, 3])),
        (torch.tensor([4]), torch.tensor([0, 1, 1])),
    ]
    first = model.tables[0]
    torch.testing.assert_close(
        first(*bags[0])[0], first.weight[1] + first.weight[3]
    )
    torch.testing.assert_close(model.tables[1](*bags[1])[1], torch.zeros(4))

    logits = model(numeric, bags)
    loss = F.binary_cross_entropy_with_logits(logits, torch.tensor([1.0, 0.0]))
    loss.backward()
    # 本步没有查第一张表的第 4 行；其梯度为零。
    assert first.weight.grad[1].abs().sum() > 0
    assert torch.count_nonzero(first.weight.grad[4]) == 0
    print(
        "dlrm PASS: sum-pooling, triangle interaction and sparse lookup gradients"
    )


if __name__ == "__main__":
    main()
