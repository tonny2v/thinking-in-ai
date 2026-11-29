"""InfoNCE/CLIP 的双向候选分类目标与温度尺度。"""

import torch
from torch.nn import functional as F


def main():
    torch.manual_seed(7)
    left = torch.randn(4, 6, requires_grad=True)
    right = torch.randn(4, 6, requires_grad=True)
    similarity = F.normalize(left, dim=-1) @ F.normalize(right, dim=-1).T
    temperature = 0.2
    score = similarity / temperature
    label = torch.arange(4)
    one_direction = F.cross_entropy(score, label)
    manual = (-score.diag() + score.logsumexp(-1)).mean()
    torch.testing.assert_close(one_direction, manual)
    symmetric = (one_direction + F.cross_entropy(score.T, label)) / 2
    symmetric.backward()
    assert left.grad.abs().sum() > 0 and right.grad.abs().sum() > 0
    # 温度改变概率尖锐程度；这里对同一固定相似度向量核对熵。
    scores = torch.tensor([1.0, 0.0, -1.0])

    def entropy(t):
        logp = (scores / t).log_softmax(-1)
        return -(logp.exp() * logp).sum()

    assert entropy(0.2) < entropy(1.0)
    print(
        "contrastive PASS: InfoNCE as candidate CE; symmetric loss gradients; temperature entropy"
    )


if __name__ == "__main__":
    main()
