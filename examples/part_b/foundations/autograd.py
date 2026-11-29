"""Manual derivative, autograd, accumulation, detach and an optimizer step."""
import torch


def main():
    x = torch.tensor([[1., 2.], [3., -1.]])
    y = torch.tensor([[1.], [2.]])
    w = torch.nn.Parameter(torch.tensor([[.2], [-.3]]))
    b = torch.nn.Parameter(torch.zeros(1))
    prediction = x @ w + b
    loss = (prediction-y).square().mean()
    manual = 2 * x.T @ (prediction-y) / x.size(0)
    loss.backward()
    torch.testing.assert_close(w.grad, manual)
    first = w.grad.clone()
    ((x @ w + b-y).square().mean()).backward()
    torch.testing.assert_close(w.grad, 2*first)  # gradients accumulate
    optimizer = torch.optim.SGD([w, b], lr=.01)
    optimizer.zero_grad(set_to_none=True)
    initial = loss.item()
    ((x @ w + b-y).square().mean()).backward()
    optimizer.step()
    final = (x @ w+b-y).square().mean().item()
    assert final < initial
    z = torch.tensor(2., requires_grad=True)
    stopped = (z*3).detach()
    (stopped*z).backward()
    assert z.grad.item() == 6  # not derivative of 3*z*z, because one path is detached
    scalar = torch.tensor(2., requires_grad=True)
    output = torch.stack([scalar, scalar.square()])
    output.backward(torch.tensor([3., 4.]))
    assert scalar.grad.item() == 19  # vector-Jacobian product: 3 + 4*(2*2)
    print(f'autograd PASS: analytic derivative; accumulation; detach; VJP; MSE {initial:.4f}->{final:.4f}')


if __name__ == '__main__':
    main()
