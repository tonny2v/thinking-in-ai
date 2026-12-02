"""比较词袋与 GRU，并完成合成分类和下一 token 训练。"""

import torch
from torch import nn


class BagClassifier(nn.Module):
    def __init__(self):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.embedding = nn.Embedding(6, 16)
        self.head = nn.Linear(16, 2)

    def forward(self, ids):
        """沿时间轴平均词嵌入；没有位置结构，因此忽略 token 排列。"""
        return self.head(self.embedding(ids).mean(1))


class GRULanguageModel(nn.Module):
    def __init__(self):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.embedding = nn.Embedding(6, 16)
        self.rnn = nn.GRU(16, 24, batch_first=True)
        self.head = nn.Linear(24, 6)

    def forward(self, ids):
        """保留每个时间步状态，输出 [批次, 时间, 词表] logits。"""
        state, _ = self.rnn(self.embedding(ids))
        return self.head(state)


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    bag, gru = BagClassifier().eval(), GRULanguageModel().eval()
    ids = torch.tensor([[1, 2, 3, 1, 2, 4]])
    # 词的多重集与末 token 都不变，只交换前面的顺序；无记忆的逐 token 模型在末位必然相同。
    permuted = torch.tensor([[2, 1, 3, 2, 1, 4]])
    torch.testing.assert_close(bag(ids), bag(permuted))
    assert (gru(ids)[:, -1] - gru(permuted)[:, -1]).abs().max() > 1e-5
    altered = ids.clone()
    altered[:, 3:] = 5
    torch.testing.assert_close(gru(ids)[:, :3], gru(altered)[:, :3])
    # 合成标签由 token 计数决定，适合检查词袋分类流程。
    documents = torch.randint(1, 6, (400, 8))
    labels = ((documents == 1).sum(1) > (documents == 2).sum(1)).long()
    classifier_opt = torch.optim.Adam(bag.parameters(), lr=0.03)
    for _ in range(60):
        classification_loss = nn.functional.cross_entropy(
            bag(documents[:300]), labels[:300]
        )
        classifier_opt.zero_grad()
        classification_loss.backward()
        classifier_opt.step()
    with torch.no_grad():
        accuracy = (
            (bag(documents[300:]).argmax(-1) == labels[300:])
            .float()
            .mean()
            .item()
        )
    assert accuracy > 0.9
    # Fixed synthetic grammar: abcabd repeats. Evaluation uses later positions
    # of the same process, NOT held-out natural-language documents.
    # 这个循环语法用于学习顺序，不代表真实语言分布。
    stream = torch.tensor([1, 2, 3, 1, 2, 4] * 150)
    windows = stream.unfold(0, 13, 1)
    train, target = windows[:500, :-1], windows[:500, 1:]
    test, truth = windows[700:, :-1], windows[700:, 1:]
    # 开头是 a b c a。前三个输入 a b c 的三个预测目标应当是 b c a。
    torch.testing.assert_close(train[0, :3], torch.tensor([1, 2, 3]))
    torch.testing.assert_close(target[0, :3], torch.tensor([2, 3, 1]))
    torch.testing.assert_close(truth[0], stream[701:713])
    opt = torch.optim.Adam(gru.parameters(), lr=0.02)

    def loss(x, y):
        """标签已经在窗口切片时移位，按对应位置计算交叉熵。"""
        return nn.functional.cross_entropy(gru(x).flatten(0, 1), y.flatten())

    initial = loss(test, truth).item()
    for _ in range(80):
        value = loss(train, target)
        opt.zero_grad()
        value.backward()
        opt.step()
    with torch.no_grad():
        final = loss(test, truth).item()
    assert final < initial / 2
    print(
        f"classic_language PASS: bag accuracy={accuracy:.4f}; order invariance; GRU causality; synthetic NLL {initial:.4f} -> {final:.4f}"
    )


if __name__ == "__main__":
    main()
