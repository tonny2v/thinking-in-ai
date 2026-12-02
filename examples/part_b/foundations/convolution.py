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
    # 数学卷积先把核旋转 180°；同一图像上的响应符号随之反转。
    flipped = nn.functional.conv2d(image, edge.flip(-1, -2))
    assert flipped.tolist() == [[[[-3.0, -3.0], [-3.0, -3.0]]]]
    # 补零把图外当作 0：最后一行出现原图并不存在的“亮到暗”边缘。
    padded = nn.functional.conv2d(image, edge, padding=1)
    assert padded[0, 0].tolist() == [
        [0.0, 0.0, 0.0, 0.0],
        [2.0, 3.0, 3.0, 2.0],
        [2.0, 3.0, 3.0, 2.0],
        [-2.0, -3.0, -3.0, -2.0],
    ]
    # 把每个窗口展平，核点积应与 Conv2d 完全对应。
    conv = nn.Conv2d(2, 3, kernel_size=3, padding=1, stride=2)
    x = torch.randn(2, 2, 7, 7)
    windows = nn.functional.unfold(x, 3, padding=1, stride=2)
    assert windows.shape == (2, 18, 16)
    manual = (
        torch.einsum("ok,bkl->bol", conv.weight.flatten(1), windows)
        + conv.bias[None, :, None]
    )
    torch.testing.assert_close(conv(x).flatten(2), manual)
    assert conv(x).shape == (2, 3, 4, 4)
    # 只数权重：共享核 54；16 个位置各用一套核 864；全连接 98→48 为 4704。
    shared = conv.weight.numel()
    untied = shared * conv(x)[0, 0].numel()
    dense = nn.Linear(2 * 7 * 7, 3 * 4 * 4).weight.numel()
    assert (shared, untied, dense) == (54, 864, 4704)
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
        "convolution PASS: local edge; flip and padding; unfold equivalence; output size; weight count; depthwise isolation; gradients"
    )


if __name__ == "__main__":
    main()
