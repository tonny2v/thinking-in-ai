"""手算导数，再检查自动求导、梯度累积、停止梯度与参数更新。"""

import torch


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    # 两条样本、两个特征；参数 w 的形状是 [2, 1]。
    x = torch.tensor([[1.0, 2.0], [3.0, -1.0]])
    y = torch.tensor([[1.0], [2.0]])
    w = torch.nn.Parameter(torch.tensor([[0.2], [-0.3]]))
    b = torch.nn.Parameter(torch.zeros(1))
    # 先手算均方损失的导数，再与 autograd 比较。
    prediction = x @ w + b
    loss = (prediction - y).square().mean()
    manual = 2 * x.T @ (prediction - y) / x.size(0)
    loss.backward()
    torch.testing.assert_close(w.grad, manual)
    # 每次 backward 都累加到 .grad；这里故意验证累积行为。
    first = w.grad.clone()
    ((x @ w + b - y).square().mean()).backward()
    torch.testing.assert_close(w.grad, 2 * first)  # 梯度会累积
    # 清梯度、反传、更新是三个独立步骤。
    optimizer = torch.optim.SGD([w, b], lr=0.01)
    optimizer.zero_grad(set_to_none=True)
    initial = loss.item()
    ((x @ w + b - y).square().mean()).backward()
    optimizer.step()
    final = (x @ w + b - y).square().mean().item()
    assert final < initial
    # detach 只切断指定路径，不会让所有分支都停止求导。
    z = torch.tensor(2.0, requires_grad=True)
    stopped = (z * 3).detach()
    (stopped * z).backward()
    assert z.grad.item() == 6  # 一条路径已停止求导，不能按完整 3*z*z 求导
    # 非标量输出需要指定反向方向；这里计算向量—雅可比乘积。
    scalar = torch.tensor(2.0, requires_grad=True)
    output = torch.stack([scalar, scalar.square()])
    output.backward(torch.tensor([3.0, 4.0]))
    assert scalar.grad.item() == 19  # 向量—雅可比乘积：3 + 4*(2*2)
    print(
        f"autograd PASS: analytic derivative; accumulation; detach; VJP; MSE {initial:.4f}->{final:.4f}"
    )


if __name__ == "__main__":
    main()
