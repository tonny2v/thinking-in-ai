"""变长序列不能把 padding 当真实事件；按有效长度取状态和损失。"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def main():
    torch.manual_seed(7)
    lengths = torch.tensor([5, 3, 1])
    x = torch.randn(3, 5, 2)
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
        "sequences PASS: packed/individual agreement, valid-token loss, gradients"
    )


if __name__ == "__main__":
    main()
