"""二元/多类交叉熵、平滑目标、focal 与类别权重的含义。"""

import torch
from torch.nn import functional as F


def main():
    logits = torch.tensor([2.0, -1.0, 0.5], requires_grad=True)
    labels = torch.tensor([1.0, 0.0, 1.0])
    # 稳定公式直接读取 logit，不先计算概率再取 log。
    manual = F.softplus(logits) - labels * logits
    torch.testing.assert_close(
        manual,
        F.binary_cross_entropy_with_logits(logits, labels, reduction="none"),
    )
    p = logits.sigmoid()
    pt = torch.where(labels.bool(), p, 1 - p)
    focal = (1 - pt).square() * manual
    assert torch.all(focal <= manual)
    # pos_weight 只改变正类项；不是把整个批次除以权重和。
    weighted = F.binary_cross_entropy_with_logits(
        logits, labels, pos_weight=torch.tensor(3.0), reduction="none"
    )
    torch.testing.assert_close(weighted[labels == 0], manual[labels == 0])

    scores = torch.tensor(
        [[2.0, 0.0, -1.0], [-1.0, 1.0, 0.0]], requires_grad=True
    )
    target = torch.tensor([0, 1])
    distribution = F.one_hot(target, 3).float() * 0.9 + 0.1 / 3
    smoothed = -(distribution * scores.log_softmax(-1)).sum(-1).mean()
    torch.testing.assert_close(
        smoothed, F.cross_entropy(scores, target, label_smoothing=0.1)
    )
    logp = scores.log_softmax(-1)
    kl = (distribution * (distribution.log() - logp)).sum(-1).mean()
    entropy = -(distribution * distribution.log()).sum(-1).mean()
    torch.testing.assert_close(smoothed, entropy + kl)
    (manual.mean() + smoothed).backward()
    assert logits.grad.abs().sum() > 0 and scores.grad.abs().sum() > 0
    print(
        "classification PASS: stable BCE; focal scaling; positive weights; smoothed CE=entropy+KL"
    )


if __name__ == "__main__":
    main()
