"""用两份本地张量核对 Megatron 风格的先按输出切、再按输入切。"""

import torch


def split_mlp(x, up, down):
    # 用数学式 X @ W 的权重布局：[输入维，输出维]。
    up_shards = up.chunk(2, dim=1)
    down_shards = down.chunk(2, dim=0)
    left = (x @ up_shards[0]).relu() @ down_shards[0]
    right = (x @ up_shards[1]).relu() @ down_shards[1]
    # 两份输出形状相同，求和得到完整结果。在设备组内可用 all-reduce 完成。
    return left, right


def main() -> None:
    x = torch.tensor([[1.0, 2.0]])
    up = torch.tensor([[1.0, 0.0, 2.0, -1.0], [0.0, 1.0, 1.0, 1.0]])
    down = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
    left, right = split_mlp(x, up, down)
    actual = left + right
    torch.testing.assert_close(actual, (x @ up).relu() @ down)
    assert actual.tolist() == [[7.0, 6.0]]
    print(f"左分片部分和 {left.tolist()}，右分片部分和 {right.tolist()}，归约 {actual.tolist()}。")


if __name__ == "__main__":
    main()
