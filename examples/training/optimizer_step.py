"""比较整批交叉熵与按有效 token 数归约的梯度累积。"""

import copy

import torch
from torch.nn import functional as F


def update(model, optimizer, batches):
    # 分母覆盖本次更新内的全部有效标签。
    valid_tokens = sum(int((labels != -100).sum()) for _, labels in batches)
    optimizer.zero_grad(set_to_none=True)
    for features, labels in batches:
        logits = model(features)
        loss_sum = F.cross_entropy(logits, labels, ignore_index=-100, reduction="sum")
        # 每个 microbatch 的梯度累加，但 AdamW 只更新一次。
        (loss_sum / valid_tokens).backward()
    optimizer.step()


def main() -> None:
    torch.manual_seed(8)
    model = torch.nn.Linear(3, 4)
    accumulated = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    accumulated_optimizer = torch.optim.AdamW(accumulated.parameters(), lr=0.01)
    features = torch.randn(4, 3)
    labels = torch.tensor([0, -100, 1, 2])
    update(model, optimizer, [(features, labels)])
    update(accumulated, accumulated_optimizer, [(features[:2], labels[:2]), (features[2:], labels[2:])])
    for full, split in zip(model.parameters(), accumulated.parameters()):
        torch.testing.assert_close(full.grad, split.grad)
        torch.testing.assert_close(full, split)
    print("两个 microbatch 分别有 1 和 2 个有效 token；梯度与一次 AdamW 更新均与整批一致。")


if __name__ == "__main__":
    main()
