"""比较整批交叉熵与按有效 token 数归约的梯度累积。"""

import copy

import torch
from torch.nn import functional as F


def update(model, optimizer, batches):
    # batches 只包含一次更新的有限窗口。保留引用，使生成器也能再遍历。
    batches = list(batches)
    valid_tokens = sum(int((labels != -100).sum()) for _, labels in batches)
    optimizer.zero_grad(set_to_none=True)
    # 没有监督信号时跳过 AdamW，以免推进步数或发生权重衰减。
    if valid_tokens == 0:
        return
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
    microbatches = [(features[:2], labels[:2]), (features[2:], labels[2:])]
    update(accumulated, accumulated_optimizer, iter(microbatches))
    for full, split in zip(model.parameters(), accumulated.parameters()):
        torch.testing.assert_close(full.grad, split.grad)
        torch.testing.assert_close(full, split)
    # 在已有 AdamW 动量的模型上，核对全屏蔽窗口跳过整次更新。
    saved_weights = [param.detach().clone() for param in accumulated.parameters()]
    saved_steps = [state["step"].item() for state in accumulated_optimizer.state.values()]
    update(accumulated, accumulated_optimizer, [(features, torch.full_like(labels, -100))])
    for param, saved in zip(accumulated.parameters(), saved_weights):
        assert torch.equal(param, saved) and param.grad is None
    assert [state["step"].item() for state in accumulated_optimizer.state.values()] == saved_steps
    print("两个 microbatch 分别有 1 和 2 个有效 token；梯度与一次 AdamW 更新均与整批一致。")


if __name__ == "__main__":
    main()
