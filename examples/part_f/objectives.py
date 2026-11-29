"""区分概率拟合、决策成本与损失归约。"""

import torch
from torch.nn import functional as F


def main():
    logits = torch.tensor([[2.0, 0.0], [-1.0, 1.0]], requires_grad=True)
    target = torch.tensor([0, 1])
    log_probability = logits.log_softmax(-1)
    per_example = -log_probability[torch.arange(2), target]
    torch.testing.assert_close(
        per_example.mean(), F.cross_entropy(logits, target)
    )
    # mean 与 sum 的方向相同，但整体梯度尺度相差批次大小。
    mean_gradient = torch.autograd.grad(
        per_example.mean(), logits, retain_graph=True
    )[0]
    sum_gradient = torch.autograd.grad(per_example.sum(), logits)[0]
    torch.testing.assert_close(sum_gradient, 2 * mean_gradient)

    # 假设概率已经校准：误报代价 4，漏报代价 1。
    probability = torch.tensor([0.2, 0.6, 0.9])
    positive_cost = 4 * (1 - probability)
    negative_cost = probability
    decision = positive_cost < negative_cost
    assert decision.tolist() == [False, False, True]
    assert torch.equal(decision, probability > 0.8)
    print(
        "objectives PASS: likelihood=CE; reduction scale; cost-sensitive threshold differs from probability fitting"
    )


if __name__ == "__main__":
    main()
