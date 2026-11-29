"""策略梯度、PPO 裁剪代理与 DPO 配对目标；不运行 RL 训练。"""

import torch
from torch.nn import functional as F


def main():
    logits = torch.tensor([0.2, -0.1], requires_grad=True)
    # 正优势鼓励被选动作；对 advantage 本例视作给定常量。
    loss = -0.6 * logits.log_softmax(-1)[0]
    loss.backward()
    assert logits.grad[0] < 0 and logits.grad[1] > 0
    ratio = torch.tensor([1.5, 0.5, 1.0, 1.0], requires_grad=True)
    advantage = torch.tensor([1.0, -1.0, 1.0, -1.0])
    surrogate = torch.minimum(
        ratio * advantage, ratio.clamp(0.8, 1.2) * advantage
    )
    (-surrogate.mean()).backward()
    assert ratio.grad[0] == 0 and ratio.grad[1] == 0

    # 固定参考策略的 log probability；这些是整段候选的示意值。
    chosen = torch.tensor(-0.8, requires_grad=True)
    rejected = torch.tensor(-1.6, requires_grad=True)
    reference_gap = -1.0 - (-1.2)
    margin = (chosen - rejected) - reference_gap
    dpo = F.softplus(-0.1 * margin)
    dpo.backward()
    assert chosen.grad < 0 and rejected.grad > 0
    print(
        "policy_preference PASS: advantage signs; PPO surrogate clipping; reference-relative DPO gradients"
    )


if __name__ == "__main__":
    main()
