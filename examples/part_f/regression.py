"""平方、绝对、Huber、分位数与异方差高斯目标。"""

import torch
from torch.nn import functional as F


def pinball(prediction, target, quantile):
    error = target - prediction
    return torch.maximum(quantile * error, (quantile - 1) * error)


def main():
    error = torch.tensor([0.2, 2.0, 10.0], requires_grad=True)
    squared = error.square()
    absolute = error.abs()
    huber = F.huber_loss(
        error, torch.zeros_like(error), delta=1.0, reduction="none"
    )
    torch.testing.assert_close(huber, torch.tensor([0.02, 1.5, 9.5]))
    squared_gradient = torch.autograd.grad(
        squared.sum(), error, retain_graph=True
    )[0]
    huber_gradient = torch.autograd.grad(huber.sum(), error)[0]
    assert squared_gradient[-1] == 20 and huber_gradient[-1] == 1
    # 同样大小的低估/高估在 tau=0.9 下代价不同。
    loss = pinball(torch.tensor([-1.0, 1.0]), torch.zeros(2), 0.9)
    torch.testing.assert_close(loss, torch.tensor([0.9, 0.1]))

    mean = torch.tensor([0.2, -0.3], requires_grad=True)
    log_variance = torch.tensor([0.0, 0.5], requires_grad=True)
    target = torch.tensor([1.0, -1.0])
    variance = log_variance.exp()
    # 不能只让方差增大来降低平方项：log variance 同时惩罚尺度。
    nll = 0.5 * ((target - mean).square() / variance + log_variance)
    torch.testing.assert_close(
        nll.mean(), F.gaussian_nll_loss(mean, target, variance)
    )
    nll.mean().backward()
    assert mean.grad is not None and log_variance.grad is not None
    print(
        "regression PASS: robust gradients; asymmetric quantiles; Gaussian scale term"
    )


if __name__ == "__main__":
    main()
