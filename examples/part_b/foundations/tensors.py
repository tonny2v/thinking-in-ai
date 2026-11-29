"""Concrete values, axis meanings, views, broadcasting and contraction."""
import torch


def main():
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    print('x =', x.tolist())
    print('reshape(3,2) =', x.reshape(3, 2).tolist())
    print('transpose =', x.T.tolist())
    assert not torch.equal(x.reshape(3, 2), x.T)
    assert not x.T.is_contiguous()
    torch.testing.assert_close(x.T.contiguous().view(-1), torch.tensor([0., 3., 1., 4., 2., 5.]))
    # A basic slice is a view; clone before changing values you want to preserve.
    view = x[:, :1]
    assert view.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    copy = view.clone(); copy.add_(100)
    assert x[0, 0] == 0
    bias = torch.tensor([10., 20., 30.])
    print('broadcast x+bias =', (x+bias).tolist())
    expanded = bias.unsqueeze(0).expand(2, -1)
    assert expanded.stride(0) == 0  # shared storage, not two independent rows
    repeated = bias.unsqueeze(0).repeat(2, 1)
    assert repeated.untyped_storage().data_ptr() != bias.untyped_storage().data_ptr()
    print('sum over columns =', x.sum(dim=1).tolist())
    centered = x - x.mean(dim=1, keepdim=True)
    torch.testing.assert_close(centered.sum(1), torch.zeros(2))
    weight = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
    product = x @ weight
    torch.testing.assert_close(product, torch.einsum('bf,fo->bo', x, weight))
    print('matrix product =', product.tolist())
    assert torch.equal(x*x, x.square())  # elementwise, not matrix multiplication
    assert torch.stack([x, x]).shape == (2, 2, 3)
    assert torch.cat([x, x], dim=0).shape == (4, 3)
    index = torch.tensor([[2, 0], [1, 1]], dtype=torch.long)
    gathered = x.gather(1, index)
    assert gathered.tolist() == [[2., 0.], [4., 4.]]
    counts = torch.zeros(2, 3).scatter_add(1, index, torch.ones(2, 2))
    assert counts.tolist() == [[1., 0., 1.], [0., 2., 0.]]
    assert x[x > 2].tolist() == [3., 4., 5.]
    batch = torch.arange(24.).reshape(2, 4, 3)
    assert (batch @ weight).shape == (2, 4, 2)
    print('tensors PASS: values, axes, views, broadcasting, reductions, matmul, indexing')


if __name__ == '__main__':
    main()
