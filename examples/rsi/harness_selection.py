"""在冻结的月报读数上挑选单位转换规则，再打开独立月份核对迁移。"""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Report:
    source: str
    amount: int
    declared_unit: str


# 宿主返回换算后的金额（分）和额外读取单位字段的次数。
Harness = Callable[[Report], tuple[int, int]]
Case = tuple[Report, int]


def by_source(report: Report) -> tuple[int, int]:
    # 候选 A 从老月报中归纳出“甲用元，乙用分”的约定。
    factor = 100 if report.source == "甲" else 1
    return report.amount * factor, 0


def by_declared_unit(report: Report) -> tuple[int, int]:
    # 候选 B 每份多查询一次单位字段，底层给出的原始金额完全相同。
    factor = {"元": 100, "分": 1}[report.declared_unit]
    return report.amount * factor, 1


def evaluate(harness: Harness, cases: list[Case]) -> tuple[int, int]:
    correct = 0
    total_reads = 0
    for report, expected_cents in cases:
        predicted_cents, reads = harness(report)
        correct += predicted_cents == expected_cents
        total_reads += reads
    return correct, total_reads


def select_on_development(candidates: list[Harness], development: list[Case]) -> Harness:
    # 开发集运行之前约定，先比答对份数，同分时选额外调用较少的候选。
    def rank(harness: Harness) -> tuple[int, int]:
        correct, reads = evaluate(harness, development)
        return correct, -reads

    return max(candidates, key=rank)


def main() -> None:
    development = [
        (Report("甲", 12, "元"), 1200), (Report("乙", 700, "分"), 700),
        (Report("甲", 30, "元"), 3000), (Report("乙", 400, "分"), 400),
    ]
    for harness, expected in ((by_source, (4, 0)), (by_declared_unit, (4, 4))):
        correct, reads = evaluate(harness, development)
        assert (correct, reads) == expected
        print(f"开发集 {harness.__name__}：答对 {correct}/4，额外读取 {reads} 次")

    selected = select_on_development([by_source, by_declared_unit], development)
    assert selected is by_source
    # 冻结选择后才打开新月份。其中两份月报更换了书写单位。
    held_out = [
        (Report("甲", 1900, "分"), 1900), (Report("乙", 9, "元"), 900),
        (Report("甲", 5, "元"), 500), (Report("乙", 620, "分"), 620),
    ]
    correct, reads = evaluate(selected, held_out)
    assert (correct, reads) == (2, 0)
    print(f"选中 {selected.__name__}，新月份答对 {correct}/4，额外读取 {reads} 次")


if __name__ == "__main__":
    main()
