"""SASRec 风格序列推荐：因果编码、逐位置监督和候选打分。"""

import torch
from torch import nn
from torch.nn import functional as F


class TinySASRec(nn.Module):
    def __init__(self, item_count, max_length):
        super().__init__()
        self.items = nn.Embedding(item_count + 1, 16, padding_idx=0)
        self.position = nn.Embedding(max_length, 16)
        self.encoder = nn.TransformerEncoderLayer(
            16,
            4,
            dim_feedforward=32,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )

    def forward(self, history):
        # 示例使用非空、右补零的历史。两种掩码分别限制未来与 padding 键。
        padding = history == 0
        length = history.size(1)
        future = torch.ones(length, length, dtype=torch.bool).triu(1)
        state = self.items(history) + self.position(torch.arange(length))
        state = self.encoder(
            state, src_mask=future, src_key_padding_mask=padding
        )
        return state.masked_fill(padding[..., None], 0)

    def item_scores(self, state, ids):
        # 输出打分沿用输入的物品表，只对给定 ID 计算点积。
        return (state * self.items(ids)).sum(-1)


def main():
    torch.manual_seed(7)
    model = TinySASRec(item_count=12, max_length=5)
    sequence = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 0, 0, 0]])
    history, positive = sequence[:, :-1], sequence[:, 1:]
    # 这里固定负样本以便复算。原实现会按用户历史随机排除已见物品。
    # 第二行后三格没有标签，故意填入物品 12：目标掩码必须让它拿不到梯度。
    negative = torch.tensor([[8, 9, 10, 11], [9, 12, 12, 12]])
    valid = positive != 0
    state = model(history)
    pos = model.item_scores(state, positive)
    neg = model.item_scores(state, negative)
    loss = (F.softplus(-pos[valid]) + F.softplus(neg[valid])).mean()
    loss.backward()
    # 第 0 行由 padding_idx 固定为零梯度；第 12 行检验目标掩码确实生效。
    assert model.items.weight.grad[0].abs().sum() == 0
    assert model.items.weight.grad[7].abs().sum() > 0
    assert model.items.weight.grad[12].abs().sum() == 0

    with torch.no_grad():
        # 同一前缀后接其他物品，前缀表示不能改变。
        changed = history.clone()
        changed[0, 2:] = torch.tensor([10, 11])
        torch.testing.assert_close(model(changed)[0, :2], state[0, :2])

        # 在线排名取最后有效时刻，不能误取右侧的补零位置。
        last_index = (history != 0).sum(1) - 1
        last = state[torch.arange(history.size(0)), last_index]
        candidates = torch.tensor([5, 8, 9])
        scores = last @ model.items(candidates).T
        einsum_scores = model.item_scores(last[:, None, :], candidates[None, :])
        torch.testing.assert_close(scores, einsum_scores)
    print(
        "sasrec PASS: shifted positives, padding/causality, sampled loss and candidate scoring"
    )


if __name__ == "__main__":
    main()
