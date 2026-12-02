"""复算图 2.16-2：三种标签移位的测试 NLL，以及正确移位时的逐位置 NLL。"""

import math

import torch
from torch import nn

from transformer import TinyDecoder


def run(shift, seed=7):
    """shift=0：model(ids) 对 ids；shift=k：model(ids[:, :-k]) 对 ids[:, k:]。"""
    torch.manual_seed(seed)
    model = TinyDecoder()
    # 数据、划分、优化器与步数和 transformer.py 的 main 相同，只改移位量。
    windows = torch.tensor([1, 2, 3, 1, 2, 4] * 140).unfold(0, 13, 1)
    train, test = windows[:120], windows[650:]
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)

    def nll(ids):
        """输入取前 T-shift 个位置，标签取后 T-shift 个位置。"""
        T = ids.size(1)
        return nn.functional.cross_entropy(
            model(ids[:, : T - shift]).flatten(0, 1), ids[:, shift:].flatten()
        )

    before = nll(test).item()
    for _ in range(100):
        loss = nll(train)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        after = nll(test).item()
        # 6 种训练窗口各取一个，按移位量算逐位置 NLL（图左热图只用 shift=1）。
        uniq = torch.unique(train, dim=0)
        T = uniq.size(1)
        logp = model(uniq[:, : T - shift]).log_softmax(-1)
        per = -logp.gather(-1, uniq[:, shift:, None])[..., 0]
    return before, after, uniq, per


def main():
    torch.set_num_threads(1)
    # 移一位：6 种窗口共 72 个预测，4 个无法区分 c/d，等权下限 4·ln2/72。
    floor = 4 * math.log(2) / 72
    # 移两位：6 种窗口共 66 个预测，只有 1 对无法区分，下限 2·ln2/66。
    floor2 = 2 * math.log(2) / 66
    results = {}
    for shift in (0, 1, 2):
        before, after, uniq, per = run(shift)
        results[shift] = after
        print(f"shift{shift} {before:.4f}->{after:.4f}")
        # 三种移位都能通过“训练后小于训练前一半”，这条检查分辨不了移位对错。
        assert after < before / 2, (shift, before, after)
        if shift == 1:
            for row, p in zip(uniq.tolist(), per.tolist()):
                print(row[:7], [round(v, 3) for v in p])
            assert (per > 0.5).sum().item() == 4
            assert (per[per <= 0.5] < 0.01).all()
    # 只有正确移位落在它自己任务的下限附近；不移位看得见答案，跌到下限以下。
    assert floor * 0.9 < results[1] < floor + 0.01, results[1]
    assert results[0] < floor * 0.9, results[0]
    assert floor2 * 0.9 < results[2] < floor * 0.9, results[2]
    print(
        f"transformer_shift_probe PASS: shift-1 floor {floor:.4f}; "
        f"shift-2 floor {floor2:.4f}; only shift-1 lands in its band"
    )


if __name__ == "__main__":
    main()
