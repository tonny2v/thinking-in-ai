"""用固定站点的两套误差演示成对差及站点重抽。"""

from itertools import product
from statistics import mean


def paired_station_gaps(a: list[float], b: list[float]) -> list[float]:
    # 两个列表以同一站点顺序排列。相减前不要分别对它们排序。
    return [a_error - b_error for a_error, b_error in zip(a, b, strict=True)]


def bootstrap_means(gaps: list[float]) -> list[float]:
    # 三个站点时只有 3³ 个有序重抽组合，枚举可以核对每种结果。
    # 真实数据规模较大时改用随机抽样，每次仍抽整个站点。
    return sorted(mean(batch) for batch in product(gaps, repeat=len(gaps)))


def main() -> None:
    gaps = paired_station_gaps([4, 4, 10], [5, 5, 8])
    distribution = bootstrap_means(gaps)
    assert gaps == [-1, -1, 2] and mean(gaps) == 0
    assert len(distribution) == 27 and distribution.count(0) == 12
    assert (distribution[0], distribution[-1]) == (-1, 2)
    print(f"逐站点损失差 A−B：{gaps}，平均差 {mean(gaps):.2f}")
    print(f"27 种重抽中，12 种差值为零，范围 [{distribution[0]}, {distribution[-1]}]")


if __name__ == "__main__":
    main()
