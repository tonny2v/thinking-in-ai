"""手算投机采样的概率账，以及批量校验的成本。"""

from fractions import Fraction
from itertools import accumulate
from math import prod


def corrected_distribution(target, draft):
    # 两个分布用同一张词表。接受候选 i 的概率质量为 min(p_i, q_i)。
    accepted = [min(p, q) for p, q in zip(target, draft)]
    rejected = 1 - sum(accepted)

    # 拒绝后，把概率只补到草稿抽得不够多的 token 上。
    residual = [max(p - q, 0) for p, q in zip(target, draft)]
    if not rejected:
        return accepted, rejected, accepted
    replacement = [weight / sum(residual) for weight in residual]
    output = [mass + rejected * draw for mass, draw in zip(accepted, replacement)]
    return accepted, rejected, output


def expected_commits(conditional_acceptance):
    # 接受第 i 个草稿位置，要求前 i 个位置全部通过。
    prefix_survival = accumulate(conditional_acceptance, lambda a, b: a * b)
    # 首次拒绝时有一个纠正 token。全接受时有一个额外的目标 token。
    # 这个算例不考虑 EOS 和达到输出上限的最后一轮。
    return 1 + sum(prefix_survival)


def main():
    target = [Fraction(6, 10), Fraction(4, 10)]
    draft = [Fraction(9, 10), Fraction(1, 10)]
    accepted, rejected, output = corrected_distribution(target, draft)
    print("接受质量：", *accepted, "拒绝概率：", rejected, "最终分布：", *output)
    assert output == target
    assert corrected_distribution(target, target)[2] == target

    plain_ms = 10
    round_ms = 21
    for rate in (0.8, 0.4):
        chances = [rate] * 3
        commits = expected_commits(chances)
        print(f"条件接受率 {rate:.0%}：全过 {prod(chances):.1%}，"
              f"每轮平均交付 {commits:.3f}，估算 {round_ms / commits:.2f} 毫秒/token")
        assert (round_ms / commits < plain_ms) == (rate == 0.8)


if __name__ == "__main__":
    main()
