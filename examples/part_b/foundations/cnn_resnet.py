"""残差、降采样和冻结的形状与梯度实验；不是完整 ResNet 训练。"""

import torch
from torch import nn


class DownsampleBlock(nn.Module):
    def __init__(self):
        super().__init__()
        # 主支路和捷径同时把 8×8、4 通道变成 4×4、8 通道。
        self.branch = nn.Sequential(
            nn.Conv2d(4, 8, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 8, 3, padding=1),
        )
        self.skip = nn.Conv2d(4, 8, 1, stride=2)

    def forward(self, x):
        return torch.relu(self.branch(x) + self.skip(x))


def main():
    torch.manual_seed(7)
    block = DownsampleBlock()
    x = torch.randn(2, 4, 8, 8)
    assert block(x).shape == (2, 8, 4, 4)
    # 冻结特征层后，下游头仍可训练，但不会给主干存储梯度。
    block.requires_grad_(False)
    head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 2))
    nn.functional.cross_entropy(head(block(x)), torch.tensor([0, 1])).backward()
    assert all(p.grad is None for p in block.parameters())
    assert head[-1].weight.grad.abs().sum() > 0
    # 边界不参与平移比较：有效卷积在对应内部位置保持等变。
    conv = nn.Conv2d(1, 1, 3, bias=False)
    image = torch.randn(1, 1, 9, 9)
    torch.testing.assert_close(
        conv(image[:, :, :, 1:]), conv(image)[:, :, :, 1:]
    )
    print(
        "cnn_resnet PASS: projected shortcut, freezing, interior translation equivariance"
    )


if __name__ == "__main__":
    main()
