"""用共享存储和反向累加，解释转置、广播、批量收缩与索引。"""

import torch


def main():
    # 每一行是一个对象；转置只改变读数顺序，不立即复制数据。
    x = torch.arange(6.0).reshape(2, 3)
    transposed = x.T
    assert transposed.stride() == (1, 3)
    assert (
        transposed.untyped_storage().data_ptr()
        == x.untyped_storage().data_ptr()
    )
    # contiguous 为“按列读取”的新顺序安排连续存储。
    packed = transposed.contiguous()
    assert packed.flatten().tolist() == [0, 3, 1, 4, 2, 5]

    # 同一偏置被四条样本使用，反向时四份贡献相加。
    bias = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    (torch.zeros(4, 3) + bias).sum().backward()
    torch.testing.assert_close(bias.grad, torch.full((3,), 4.0))

    # Q 的行是查询、K 的行是候选；公共的最后一维被求和。
    # 四条轴长度互不相同（H=2、Lq=3、Lk=5、d=4），漏写转置或换错轴会直接报错。
    q = torch.arange(24.0).reshape(1, 2, 3, 4)
    k = torch.arange(40.0).reshape(1, 2, 5, 4)
    score = q @ k.transpose(-1, -2)
    assert score.shape == (1, 2, 3, 5)
    torch.testing.assert_close(score, torch.einsum("bhqd,bhkd->bhqk", q, k))

    # 重复读取同一位置会在反向中累积，而不是覆盖。
    table = torch.arange(3.0, requires_grad=True)
    table[torch.tensor([0, 0, 2])].sum().backward()
    torch.testing.assert_close(table.grad, torch.tensor([2.0, 0.0, 1.0]))
    print(
        "layout PASS: strides, storage, broadcast gradients, batched contraction, repeated indices"
    )


if __name__ == "__main__":
    main()
