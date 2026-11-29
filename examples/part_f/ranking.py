"""配对排序、间隔损失与候选集合上的 softmax。"""

import torch
from torch.nn import functional as F


def main():
    positive = torch.tensor([2.0, 0.0], requires_grad=True)
    negative = torch.tensor([0.0, 1.0], requires_grad=True)
    gap = positive - negative
    bpr = F.softplus(-gap)
    torch.testing.assert_close(bpr, -F.logsigmoid(gap))
    shifted = F.softplus(-((positive + 7) - (negative + 7)))
    torch.testing.assert_close(bpr, shifted)
    hinge = F.relu(1 - gap)
    assert hinge.tolist() == [0.0, 2.0]
    bpr.mean().backward()
    assert torch.all(positive.grad < 0) and torch.all(negative.grad > 0)

    # 候选集合改变，同一个正例的相对概率也会改变。
    small = torch.tensor([[2.0, 0.0]])
    large = torch.tensor([[2.0, 0.0, 3.0]])
    assert F.cross_entropy(large, torch.tensor([0])) > F.cross_entropy(
        small, torch.tensor([0])
    )
    print(
        "ranking PASS: BPR/logistic equivalence; score-shift invariance; margin; candidate-set effect"
    )


if __name__ == "__main__":
    main()
