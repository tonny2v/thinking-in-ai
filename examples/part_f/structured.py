"""掩码像素目标、soft Dice 和能量/力的复合损失。"""

import torch
from torch.nn import functional as F


def masked_bce(logits, target, valid):
    if not valid.any():
        raise ValueError("没有有效监督位置，须显式跳过或处理该批次")
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (loss * valid).sum() / valid.sum()


def soft_dice(probability, target, valid, epsilon=1e-6):
    intersection = (probability * target * valid).sum(-1)
    denominator = ((probability + target) * valid).sum(-1)
    return 1 - (2 * intersection + epsilon) / (denominator + epsilon)


def main():
    logits = torch.tensor([[1.0, -2.0, 4.0, -3.0]], requires_grad=True)
    target = torch.tensor([[1.0, 0.0, 0.0, 1.0]])
    valid = torch.tensor([[True, True, False, False]])
    baseline = masked_bce(logits, target, valid)
    changed = logits.detach().clone()
    changed[:, 2:] += 100
    torch.testing.assert_close(baseline, masked_bce(changed, target, valid))
    empty = torch.zeros(1, 4)
    torch.testing.assert_close(
        soft_dice(empty, empty, torch.ones_like(empty)), torch.zeros(1)
    )
    (baseline + soft_dice(logits.sigmoid(), target, valid).mean()).backward()
    assert logits.grad[0, 2:].abs().sum() == 0

    # 力目标继续对能量参数求导，所以计算力时必须保留求导图。
    coefficient = torch.tensor(1.0, requires_grad=True)
    coordinate = torch.tensor([1.0, 2.0], requires_grad=True)
    energy = coefficient * coordinate.square()
    force = -torch.autograd.grad(energy.sum(), coordinate, create_graph=True)[0]
    energy_loss = F.mse_loss(energy, 2 * coordinate.detach().square())
    force_loss = F.mse_loss(force, -4 * coordinate.detach())
    # 单独核对力损失对系数的梯度，再检查合并时的权重。
    force_gradient = torch.autograd.grad(force_loss, coefficient, retain_graph=True)[0]
    torch.testing.assert_close(force_gradient, torch.tensor(-20.0))
    (energy_loss + 0.1 * force_loss).backward()
    torch.testing.assert_close(coefficient.grad, torch.tensor(-19.0))
    print(
        "structured PASS: masked gradients; empty Dice convention; energy/force composite gradients"
    )


if __name__ == "__main__":
    main()
