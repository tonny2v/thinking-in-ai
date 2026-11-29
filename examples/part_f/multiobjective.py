"""两项损失的梯度可以冲突；量纲缩放会改变加权和。"""

import torch


def main():
    parameter = torch.tensor(0.0, requires_grad=True)
    first = (parameter - 1).square()
    second = (parameter + 1).square()
    a = torch.autograd.grad(first, parameter, retain_graph=True)[0]
    b = torch.autograd.grad(second, parameter, retain_graph=True)[0]
    combined = torch.autograd.grad(
        first + second, parameter, retain_graph=True
    )[0]
    scaled = torch.autograd.grad(100 * first + second, parameter)[0]
    assert a == -2 and b == 2 and combined == 0 and scaled == -198
    # 总梯度为零并不意味着两项都各自达到最小。
    assert first == 1 and second == 1
    print(
        "multiobjective PASS: opposing gradients cancel; scale changes compromise; stationarity is not per-task optimality"
    )


if __name__ == "__main__":
    main()
