"""从具体数值理解张量的轴、布局、广播、矩阵乘法与索引。"""

import torch


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    # 创建两行三列的数表；每行代表一个对象，每列代表一个坐标。
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    print("x =", x.tolist())
    print("reshape(3,2) =", x.reshape(3, 2).tolist())
    print("transpose =", x.T.tolist())
    assert not torch.equal(x.reshape(3, 2), x.T)
    assert not x.T.is_contiguous()
    torch.testing.assert_close(
        x.T.contiguous().view(-1), torch.tensor([0.0, 3.0, 1.0, 4.0, 2.0, 5.0])
    )
    # 基本切片共享存储：改视图会写回原表；需要独立修改时先 clone。
    view = x[:, :1]
    assert view.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    copy = view.clone()
    copy.add_(100)
    assert x[0, 0] == 0
    view.add_(100)
    assert x[0, 0] == 100  # 视图的改动直接出现在 x 中
    view.sub_(100)  # 复原，后面的算例沿用原值
    # 把同一组列偏置广播到每一行，不是复制规则。
    bias = torch.tensor([10.0, 20.0, 30.0])
    print("broadcast x+bias =", (x + bias).tolist())
    expanded = bias.unsqueeze(0).expand(2, -1)
    assert expanded.stride(0) == 0  # 共享存储，并非两行独立副本
    repeated = bias.unsqueeze(0).repeat(2, 1)
    assert (
        repeated.untyped_storage().data_ptr()
        != bias.untyped_storage().data_ptr()
    )
    print("sum over columns =", x.sum(dim=1).tolist())
    centered = x - x.mean(dim=1, keepdim=True)
    torch.testing.assert_close(centered.sum(1), torch.zeros(2))
    # 沿公共的特征轴求和，三个输入坐标组合成两个输出坐标。
    weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    product = x @ weight
    torch.testing.assert_close(product, torch.einsum("bf,fo->bo", x, weight))
    print("matrix product =", product.tolist())
    assert torch.equal(x * x, x.square())  # 逐元素相乘，不是矩阵乘法
    assert torch.stack([x, x]).shape == (2, 2, 3)
    assert torch.cat([x, x], dim=0).shape == (4, 3)
    # gather 是按表读取；scatter_add 在重复目标位置累加。
    index = torch.tensor([[2, 0], [1, 1]], dtype=torch.long)
    gathered = x.gather(1, index)
    assert gathered.tolist() == [[2.0, 0.0], [4.0, 4.0]]
    counts = torch.zeros(2, 3).scatter_add(1, index, torch.ones(2, 2))
    assert counts.tolist() == [[1.0, 0.0, 1.0], [0.0, 2.0, 0.0]]
    assert x[x > 2].tolist() == [3.0, 4.0, 5.0]
    # 重复目标：c[idx] += 1 只写回一次；累加算子 index_add_ 才把贡献合并。
    idx = torch.tensor([1, 1])
    naive = torch.zeros(3)
    naive[idx] += 1
    assert naive.tolist() == [0.0, 1.0, 0.0]
    summed = torch.zeros(3).index_add_(0, idx, torch.ones(2))
    assert summed.tolist() == [0.0, 2.0, 0.0]
    batch = torch.arange(24.0).reshape(2, 4, 3)
    assert (batch @ weight).shape == (2, 4, 2)
    print(
        "tensors PASS: values, axes, views, broadcasting, reductions, matmul, indexing"
    )


if __name__ == "__main__":
    main()
