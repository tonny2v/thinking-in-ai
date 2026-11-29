"""观察局部核响应，并验证卷积窗口、通道隔离和梯度。"""

import torch
from torch import nn


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    # 手工构造上下明暗不同的图像，用局部核检测变化。
    image = torch.zeros(1, 1, 4, 4)
    image[:, :, 2:] = 1
    edge = torch.tensor(
        [[[[-1.0, -1.0, -1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]]]
    )
    response = nn.functional.conv2d(image, edge)
    assert response.tolist() == [[[[3.0, 3.0], [3.0, 3.0]]]]
    print("horizontal-edge response =", response.flatten().tolist())
    # 把每个窗口展平，核点积应与 Conv2d 完全对应。
    conv = nn.Conv2d(2, 3, kernel_size=3, padding=1, stride=2)
    x = torch.randn(2, 2, 7, 7)
    windows = nn.functional.unfold(x, 3, padding=1, stride=2)
    manual = (
        torch.einsum("ok,bkl->bol", conv.weight.flatten(1), windows)
        + conv.bias[None, :, None]
    )
    torch.testing.assert_close(conv(x).flatten(2), manual)
    assert conv(x).shape == (2, 3, 4, 4)
    # 分组卷积隔离通道：改另一通道不能影响当前输出。
    depthwise = nn.Conv2d(2, 2, 3, padding=1, groups=2, bias=False)
    changed = x.clone()
    changed[:, 1] += 100
    torch.testing.assert_close(depthwise(x)[:, 0], depthwise(changed)[:, 0])
    # 接上空间汇总和分类头，检查梯度确实传到卷积核。
    classifier = nn.Sequential(
        conv, nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2)
    )
    nn.functional.cross_entropy(classifier(x), torch.tensor([0, 1])).backward()
    assert conv.weight.grad.abs().sum() > 0
    print(
        "convolution PASS: local edge; unfold equivalence; output size; depthwise isolation; gradients"
    )


if __name__ == "__main__":
    main()
