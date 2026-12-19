"""核对策略梯度、PPO 裁剪、GRPO 与 GSPO 的归约顺序，以及 DPO 配对目标。"""

import torch
from torch.nn import functional as F


def check_gspo():
    # 同一条回答的两个生成位置。第三项模拟工具返回，不参与策略更新。
    log_ratio = torch.tensor([1.5, 2 / 3, 4.0]).log().requires_grad_()
    valid = torch.tensor([True, True, False])
    delta = log_ratio[valid]
    s = delta.mean().exp()
    torch.testing.assert_close(s, torch.tensor(1.0))

    def gain(r, a):
        return torch.minimum(r * a, r.clamp(0.8, 1.2) * a)

    # 分别对每个位置的 log 比求导。这里最大化增益，写成损失时要取负。
    grpo = gain(delta.exp(), 1.0).mean()
    gspo = gain(s, 1.0)
    torch.testing.assert_close(grpo, torch.tensor(14 / 15))
    grad_token, = torch.autograd.grad(grpo, log_ratio, retain_graph=True)
    grad_seq, = torch.autograd.grad(gspo, log_ratio)
    torch.testing.assert_close(grad_token, torch.tensor([0.0, 1 / 3, 0.0]))
    torch.testing.assert_close(grad_seq, torch.tensor([0.5, 0.5, 0.0]))

    # 同一组比率换成负优势，逐位置裁剪改在下界起作用。
    torch.testing.assert_close(gain(delta.exp(), -1.0).mean(), torch.tensor(-1.15))
    torch.testing.assert_close(gain(s, -1.0), torch.tensor(-1.0))

    # 两个比率都为 1.5 时，正优势下整条回答的代理增益进入平台。
    both = torch.tensor([1.5, 1.5]).log().requires_grad_()
    flat, = torch.autograd.grad(gain(both.mean().exp(), 1.0), both)
    torch.testing.assert_close(flat, torch.zeros_like(both))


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

    check_gspo()

    # 固定参考策略的 log probability；这些是整段候选的示意值。
    chosen = torch.tensor(-0.8, requires_grad=True)
    rejected = torch.tensor(-1.6, requires_grad=True)
    reference_gap = -1.0 - (-1.2)
    margin = (chosen - rejected) - reference_gap
    dpo = F.softplus(-0.1 * margin)
    dpo.backward()
    assert chosen.grad < 0 and rejected.grad > 0
    print(
        "policy_preference PASS: advantage signs; PPO clipping; GRPO/GSPO gradients; DPO margin"
    )


if __name__ == "__main__":
    main()
