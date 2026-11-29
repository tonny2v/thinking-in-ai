"""在同一批曝光上配对比较两个点击预测方案，以用户为重采样单位。"""

from collections import defaultdict
from random import Random
from statistics import fmean, quantiles

if __package__:
    from .exposure_log import load_log
    from .subgroups import brier_loss
else:
    from exposure_log import load_log
    from subgroups import brier_loss


def user_differences(exposures):
    """正数表示 B 的 Brier 损失比 A 低。每人最终只产生一个差值。"""
    by_user = defaultdict(list)
    for row in exposures:
        # 两份预测共用这次曝光的商品和点击标签。
        difference = brier_loss("A", row) - brier_loss("B", row)
        by_user[row.user].append(difference)
    return [fmean(differences) for differences in by_user.values()]


def paired_interval(groups, *, repeats=10000, seed=82):
    """每组内重抽整位用户，再按给定的人群权重合并。"""
    random = Random(seed)
    means = []
    for _ in range(repeats):
        # 若两组权重是固定的，每轮保持权重，只让各组抽到的人变化。
        combined = 0.0
        for differences, weight in groups:
            sampled = random.choices(differences, k=len(differences))
            combined += weight * fmean(sampled)
        means.append(combined)
    percentiles = quantiles(means, n=200, method="inclusive")
    return percentiles[4], percentiles[194]  # 第 2.5 和 97.5 百分位


def main():
    # 与前章复用相同的测试日期、预测函数和损失，方案固定后才读取标签。
    rows = [row for row in load_log() if row.day >= 5]
    differences = user_differences(rows)
    lower, upper = paired_interval([(differences, 1.0)])
    print(f"测试用户 {len(differences)}，曝光 {len(rows)}")
    print(f"用户等权的平均差 A−B = {fmean(differences):+.5f}")
    print(f"用户配对 bootstrap 95% 百分位区间 = [{lower:+.5f}, {upper:+.5f}]")
    # 与第 7.3 章的假设一致，所有人记录数相同，用户比例和曝光比例一一对应。
    fixed_mix = [
        (user_differences(row for row in rows if row.cohort == cohort), weight)
        for cohort, weight in (("returning", 0.10), ("new", 0.90))
    ]
    target_difference = sum(weight * fmean(group) for group, weight in fixed_mix)
    target_lower, target_upper = paired_interval(fixed_mix)
    assert abs(target_difference - 0.0147578125) < 1e-12
    print(f"固定九成新用户: A−B = {target_difference:+.5f}, 区间 [{target_lower:+.5f}, {target_upper:+.5f}]")
    # 消除十进制概率转换为浮点数带来的末位误差。
    signs = [round(d, 12) for d in differences]
    print("B 损失较低 / 相同 / 较高的用户数 =",
          sum(d > 0 for d in signs), "/", signs.count(0), "/",
          sum(d < 0 for d in signs))


if __name__ == "__main__":
    main()
