"""用合成盲评和固定的本地候选函数，核对两种生成评测的计分单位。"""

from collections import Counter
from fractions import Fraction


def consolidate(first_vote, swapped_vote):
    """第一轮左 A 右 B，换序后左 B 右 A。相同题的两个票只算一个结果。"""
    first_order = {"左": "A", "右": "B", "平": "平"}
    swapped_order = {"左": "B", "右": "A", "平": "平"}
    first = first_order[first_vote]
    second = swapped_order[swapped_vote]
    return first if first == second else "不一致"


def clamp_both(value):
    """候选甲将分数限制在闭区间 [0, 100]。"""
    return max(0, min(100, value))


def clamp_upper(value):
    """候选乙只检查上界，便于观察漏测负数的影响。"""
    return min(100, value)


def main():
    # 每行是一道题，两栏记录裁判看到的版面位置。以下四行均为教学设定。
    votes = [("左", "右"), ("右", "左"), ("平", "平"), ("左", "左")]
    counts = Counter(consolidate(*pair) for pair in votes)
    assert counts == {"A": 1, "B": 1, "平": 1, "不一致": 1}
    assert consolidate("平", "右") == "不一致"

    # 分母按题目计。顺序一致率与一致题上的含平局得分分别报告。
    agreed = counts["A"] + counts["B"] + counts["平"]
    coverage = Fraction(agreed, len(votes))
    points = counts["A"] + Fraction(counts["平"], 2)
    assert coverage == Fraction(3, 4) and points / agreed == Fraction(1, 2)
    print(f"顺序一致题 {agreed}/{len(votes)}，A 在一致题上的得分率 {points / agreed}")

    # 两份固定的本地函数做同一题。每个候选须通过全部四个断言。
    cases = [(-5, 0), (0, 0), (42, 42), (120, 100)]
    candidates = [clamp_both, clamp_upper]
    results = [[fn(value) == target for value, target in cases] for fn in candidates]
    assert results == [[True, True, True, True], [False, True, True, True]]
    passed = sum(all(row) for row in results)
    assert passed == 1
    print(f"整题通过的候选 {passed}/{len(candidates)}，各候选通过用例数 {[sum(row) for row in results]}")


if __name__ == "__main__":
    main()
