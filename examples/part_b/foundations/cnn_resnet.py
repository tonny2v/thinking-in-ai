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
    # requires_grad_(False) 只停梯度；训练模式下 BatchNorm 仍更新运行统计，eval() 才停止。
    norm = nn.BatchNorm2d(8).requires_grad_(False)
    before = norm.running_mean.clone()
    norm(block(x))
    assert not torch.equal(before, norm.running_mean)
    norm.eval()
    before = norm.running_mean.clone()
    norm(block(x))
    assert torch.equal(before, norm.running_mean)
    # 边界不参与平移比较：有效卷积在对应内部位置保持等变。
    conv = nn.Conv2d(1, 1, 3, bias=False)
    image = torch.randn(1, 1, 9, 9)
    torch.testing.assert_close(
        conv(image[:, :, :, 1:]), conv(image)[:, :, :, 1:]
    )
    # stride=2 改变采样相位：平移 1 格不再是输出的平移，平移 2 格才对应输出移动 1 格。
    pulse = torch.zeros(1, 1, 9)
    pulse[..., 3] = 1.0
    box = torch.ones(1, 1, 3)

    def strided(signal):
        return nn.functional.conv1d(signal, box, stride=2).flatten().tolist()

    assert strided(pulse) == [0.0, 1.0, 0.0, 0.0]
    assert strided(torch.roll(pulse, 1, -1)) == [0.0, 1.0, 1.0, 0.0]
    assert strided(torch.roll(pulse, 2, -1)) == [0.0, 0.0, 1.0, 0.0]
    # 零填充使全局汇总依赖位置：同一 2×2 图案放在中心与角落，求和不同，最大值相同。
    ones = nn.Conv2d(1, 1, 3, padding=1, bias=False)
    nn.init.ones_(ones.weight)
    center = torch.zeros(1, 1, 8, 8)
    center[..., 3:5, 3:5] = 1.0
    corner = torch.zeros(1, 1, 8, 8)
    corner[..., 0:2, 0:2] = 1.0
    with torch.no_grad():
        assert ones(center).sum().item() == 36.0
        assert ones(corner).sum().item() == 25.0
        assert ones(center).max().item() == ones(corner).max().item() == 4.0
    print(
        "cnn_resnet PASS: projected shortcut, freezing, BN buffers, interior equivariance, stride phase, padding"
    )


if __name__ == "__main__":
    main()
