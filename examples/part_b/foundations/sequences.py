"""变长序列不能把 padding 当真实事件；按有效长度取状态和损失。"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def main():
    torch.manual_seed(7)
    lengths = torch.tensor([5, 3, 1])
    x = torch.randn(3, 5, 2)
    # 补齐位置置零；零输入仍会经偏置和递归项推动 GRU 状态。
    x[torch.arange(5)[None] >= lengths[:, None]] = 0
    rnn = nn.GRU(2, 4, batch_first=True)
    # packed 输入只处理有效时间步，长度张量保留在 CPU。
    packed = pack_padded_sequence(
        x, lengths, batch_first=True, enforce_sorted=False
    )
    packed_out, final = rnn(packed)
    output, _ = pad_packed_sequence(
        packed_out, batch_first=True, total_length=5
    )
    for i, length in enumerate(lengths.tolist()):
        # 与逐条、不含 padding 的计算逐一核对。
        one, one_final = rnn(x[i : i + 1, :length])
        torch.testing.assert_close(final[:, i : i + 1], one_final)
        torch.testing.assert_close(output[i, :length], one[0])

    # 按各自末位置读取：output[i, length - 1] 就是第 i 条的最终状态。
    last = output[torch.arange(3), lengths - 1]
    torch.testing.assert_close(last, final[0])
    # 对照：不 pack 时，右补齐的有效位置输出不变，但短序列的最后一列
    # 是被 padding 推动后的状态，不是真正末状态。
    naive_out, naive_final = rnn(x)
    for i, length in enumerate(lengths.tolist()):
        torch.testing.assert_close(naive_out[i, :length], output[i, :length])
    torch.testing.assert_close(naive_final[:, 0], final[:, 0])
    gap = (naive_final[0, 1:] - final[0, 1:]).abs().amax(dim=1)
    assert (gap > 1e-2).all(), gap

    # 逐 token 损失只平均有效位置；补齐标签不应提供监督。
    logits = nn.Linear(4, 3)(output)
    labels = torch.zeros(3, 5, dtype=torch.long)
    valid = torch.arange(5)[None] < lengths[:, None]
    losses = nn.functional.cross_entropy(
        logits.flatten(0, 1), labels.flatten(), reduction="none"
    ).reshape(3, 5)
    loss = (losses * valid).sum() / valid.sum()
    loss.backward()
    assert torch.isfinite(loss)
    print(
        "sequences PASS: packed/individual agreement, last-position state, "
        "unpacked contrast, valid-token loss, gradients"
    )


if __name__ == "__main__":
    main()
