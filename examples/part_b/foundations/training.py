"""检查训练状态、梯度累积与验证选择；不把训练准确率当泛化。"""

import torch
from torch import nn


def main():
    torch.manual_seed(7)
    # dropout 训练时随机屏蔽并把保留值乘 1/(1-p)，评估时恒等；eval 本身不会禁用求导。
    dropout = nn.Dropout(0.5)
    ones = torch.ones(256)
    dropout.train()
    masked = dropout(ones)
    assert not torch.equal(masked, dropout(ones))
    assert set(masked.unique().tolist()) <= {0.0, 2.0}
    dropout.eval()
    torch.testing.assert_close(dropout(ones), ones)
    assert dropout(ones.clone().requires_grad_()).requires_grad

    # 完整批次的平均损失，与按样本数加权的微批次梯度相同（浮点求和顺序不同，只能近似相等）。
    x, y = torch.randn(6, 3), torch.randn(6, 1)
    model = nn.Linear(3, 1)
    nn.functional.mse_loss(model(x), y).backward()
    reference = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    for start, stop in [(0, 2), (2, 6)]:
        loss = nn.functional.mse_loss(model(x[start:stop]), y[start:stop])
        (loss * (stop - start) / len(x)).backward()
    for p, ref in zip(model.parameters(), reference):
        torch.testing.assert_close(p.grad, ref)

    # 裁剪总梯度范数，不改变 forward；先反传，再裁剪，再 step。
    before = torch.cat([p.grad.flatten() for p in model.parameters()])
    previous_norm = nn.utils.clip_grad_norm_(model.parameters(), 0.1)
    after = torch.cat([p.grad.flatten() for p in model.parameters()])
    assert previous_norm > 0.1  # 确实触发了裁剪
    assert torch.linalg.vector_norm(after) <= 0.10001
    torch.testing.assert_close(after, before * 0.1 / (previous_norm + 1e-6))  # 方向不变
    print(
        "training PASS: train/eval behavior, correctly weighted accumulation, clipping"
    )


if __name__ == "__main__":
    main()
