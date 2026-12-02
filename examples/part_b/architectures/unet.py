"""两层 U-Net：下采样获得范围，跳连保留位置；只做形状与梯度检查。"""

import torch
from torch import nn
from torch.nn import functional as F


class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU())
        self.coarse = nn.Sequential(nn.Conv2d(4, 8, 3, padding=1), nn.ReLU())
        self.fuse = nn.Sequential(
            nn.Conv2d(12, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 1, 1)
        )

    def forward(self, x):
        # skip: [B,4,H,W]；低分辨率支路: [B,8,H/2,W/2]。
        skip = self.local(x)
        low = self.coarse(F.avg_pool2d(skip, 2))
        up = F.interpolate(
            low, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        # 沿通道拼接，不是与 ResNet 相同的逐坐标相加。
        return self.fuse(torch.cat([skip, up], dim=1))


def main():
    torch.manual_seed(7)
    model = TinyUNet()
    x = torch.randn(2, 1, 16, 16)
    prediction = model(x)
    assert prediction.shape == x.shape
    prediction.square().mean().backward()
    # local 同时位于两条支路上游，它有梯度不能证明跳连被使用；
    # 融合层输入的前 4 通道来自 skip，后 8 通道来自上采样支路。
    fuse_grad = model.fuse[0].weight.grad
    assert fuse_grad[:, :4].abs().sum() > 0  # 跳连通路
    assert fuse_grad[:, 4:].abs().sum() > 0  # 深层通路
    assert model.coarse[0].weight.grad.abs().sum() > 0
    print(
        "unet PASS: skip concatenation, restored resolution, gradients in both paths"
    )


if __name__ == "__main__":
    main()
