"""复现 2.4.4 的种子扫描：同一训练预算下，不同隐藏宽度学会 XOR 真值表的次数。"""

import math

import torch
from torch import nn

from mlp import XORModel

torch.set_num_threads(1)
# 与 mlp.py 相同的四个训练点；这里统计的是“学会真值表”，不是泛化。
X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
Y = torch.tensor([0.0, 1.0, 1.0, 0.0])
SEEDS = range(100)


class Linear2(nn.Module):
    def __init__(self, width=8):
        """与 XORModel 同形，但两层仿射之间没有 ReLU。"""
        super().__init__()
        self.hidden = nn.Linear(2, width)
        self.output = nn.Linear(width, 1)

    def forward(self, x):
        """输入 [批次, 2]，输出 logit；整体仍是一个仿射函数。"""
        return self.output(self.hidden(x)).squeeze(-1)


def fit(seed, make, steps=400):
    """按 mlp.py 的设定训练（Adam lr=0.03，全批量），返回模型、是否学会与最终损失。"""
    torch.manual_seed(seed)
    model = make()
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    for _ in range(steps):
        loss = nn.functional.binary_cross_entropy_with_logits(model(X), Y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.inference_mode():
        z = model(X)
        loss = nn.functional.binary_cross_entropy_with_logits(z, Y).item()
    return model, torch.equal((z > 0).float(), Y), loss


def failure_kind(model):
    """按隐藏层预激活区分两类失败，并核对正文描述的机制。"""
    with torch.inference_mode():
        pre = model.hidden(X)
        p = model(X).sigmoid()
    stuck = (p - 0.5).abs() < 1e-2
    if bool(stuck.all()):
        # 第一类：每个隐藏单元在四个点上要么全激活、要么全不激活，网络退化为线性模型。
        active = pre > 0
        assert bool((active.all(0) | (~active).all(0)).all())
        return "all-0.5"
    # 第二类：停在 0.5 的点上所有隐藏单元都不激活，logit 只剩输出偏置。
    assert int(stuck.sum()) == 2
    assert bool((pre[stuck] <= 0).all())
    return "two-stuck"


def main():
    """扫描种子与宽度，断言宽度 1 与无 ReLU 必然失败，并分类宽度 8 的失败种子。"""
    solved = {
        w: sum(fit(s, lambda w=w: XORModel(w))[1] for s in SEEDS)
        for w in (1, 2, 3, 4, 8)
    }
    no_relu = sum(fit(s, Linear2)[1] for s in SEEDS)
    # 宽度 1 的决策区域仍是半平面，去掉 ReLU 后整体是仿射函数，二者都不可能学会 XOR。
    assert solved[1] == 0 and no_relu == 0
    fails, kinds = [], {}
    for s in SEEDS:
        model, ok, loss = fit(s, XORModel)
        if ok:
            continue
        kind = failure_kind(model)
        # 两类失败的损失分别停在 ln 2 与 ln 2 / 2 附近。
        target = math.log(2) if kind == "all-0.5" else math.log(2) / 2
        assert abs(loss - target) < 1e-2, (s, kind, loss)
        fails.append(s)
        kinds[s] = kind
    assert len(fails) == 100 - solved[8]
    rescued = [s for s in fails if fit(s, XORModel, steps=3000)[1]]
    print(
        "mlp_seeds PASS: solved/100 by width", solved,
        "; width 8 no ReLU", no_relu,
        "; width-8 failures", kinds,
        "; rescued at 3000 steps", rescued,
    )


if __name__ == "__main__":
    main()
