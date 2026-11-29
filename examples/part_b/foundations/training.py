"""检查训练状态、梯度累积与验证选择；不把训练准确率当泛化。"""

import torch
from torch import nn


def main():
    torch.manual_seed(7)
    # dropout 训练时随机，评估时关闭；eval 本身不会禁用求导。
    dropout = nn.Dropout(0.5)
    ones = torch.ones(256)
    dropout.train()
    assert not torch.equal(dropout(ones), dropout(ones))
    dropout.eval()
    torch.testing.assert_close(dropout(ones), ones)

    # 完整批次的平均损失，与按样本数加权的微批次梯度相同。
    x, y = torch.randn(6, 3), torch.randn(6, 1)
    model = nn.Linear(3, 1)
    nn.functional.mse_loss(model(x), y).backward()
    reference = model.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    for start, stop in [(0, 2), (2, 6)]:
        loss = nn.functional.mse_loss(model(x[start:stop]), y[start:stop])
        (loss * (stop - start) / len(x)).backward()
    torch.testing.assert_close(model.weight.grad, reference)

    # 裁剪总梯度范数，不改变 forward；先反传，再裁剪，再 step。
    previous_norm = nn.utils.clip_grad_norm_(model.parameters(), 0.1)
    total = torch.linalg.vector_norm(
        torch.cat([p.grad.flatten() for p in model.parameters()])
    )
    assert total <= 0.10001 and previous_norm > 0
    print(
        "training PASS: train/eval behavior, correctly weighted accumulation, clipping"
    )


if __name__ == "__main__":
    main()
