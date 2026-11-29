"""用合成月报比较读表范围，以及相同调用上限下提前停机的效果。"""

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from math import comb


class Tool(Enum):
    TRANSACTIONS = "交易明细"
    REFUNDS = "退款明细"


@dataclass(frozen=True)
class MonthlyReport:
    reported: int
    gross: int
    transactions: tuple[tuple[str, int], ...]
    refunds: tuple[tuple[str, int], ...] | None


@dataclass(frozen=True)
class Step:
    tool: Tool
    rows: tuple[tuple[str, int], ...] | None


@dataclass(frozen=True)
class Finding:
    status: str
    remaining: int
    evidence: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()


def read_table(report: MonthlyReport, tool: Tool) -> Step:
    # 工具只读本地数据，返回 None 表示没拿到表，空元组才表示表已知为空。
    if tool is Tool.TRANSACTIONS:
        return Step(tool, report.transactions)
    if tool is Tool.REFUNDS:
        return Step(tool, report.refunds)
    raise ValueError("工具未注册")


def reconcile(report: MonthlyReport, steps: list[Step]) -> Finding:
    # 所有证据来自已执行的调用。仅凭汇总值只能发现差额。
    remaining = report.gross - report.reported
    if remaining == 0:
        return Finding("金额一致", 0)
    evidence = []
    missing = []
    for step in steps:
        if step.rows is None:
            missing.append(step.tool.value)
            continue
        if step.tool is Tool.TRANSACTIONS:
            # 这个案例约定交易编号唯一，同编号同金额的再现视为重复。
            counts = Counter(row_key for row_key, _ in step.rows)
            unique = dict(step.rows)
            if sum(amount for _, amount in step.rows) != report.gross:
                return Finding("明细与交易总额不一致", remaining)
            for row_key, amount in step.rows:
                if unique[row_key] != amount:
                    return Finding("同编号金额冲突", remaining)
            for row_key, count in counts.items():
                if count > 1:
                    remaining -= (count - 1) * unique[row_key]
                    evidence.append(f"重复交易 {row_key}")
        elif step.tool is Tool.REFUNDS:
            for refund_id, amount in step.rows:
                remaining -= amount
                evidence.append(f"退款 {refund_id}")
    if remaining == 0 and evidence:
        return Finding("差额已对上", 0, tuple(evidence))
    return Finding("证据不足", remaining, tuple(evidence), tuple(missing))


def run_audit(report: MonthlyReport, *, budget: int) -> tuple[Finding, list[Step]]:
    # 策略和宿主分开。示例用规则选择动作，真实模型也只提供这里的候选意图。
    steps: list[Step] = []
    for tool in (Tool.TRANSACTIONS, Tool.REFUNDS):
        finding = reconcile(report, steps)
        if finding.status != "证据不足" or len(steps) >= budget:
            return finding, steps
        steps.append(read_table(report, tool))
    return reconcile(report, steps), steps



def pass_all(rollouts: tuple[bool, ...], k: int) -> float:
    # 从同一任务的重复试验中等概率抽取 k 条，统计所有试验都成功的比例。
    if not 1 <= k <= len(rollouts):
        raise ValueError("k 必须介于 1 和试验总数之间")
    return comb(sum(rollouts), k) / comb(len(rollouts), k)


def main() -> None:
    cases = {
        "重复交易": MonthlyReport(6000, 7000, (("T01", 4000), ("T02", 1000), ("T02", 1000), ("T03", 1000)), ()),
        "退款": MonthlyReport(6000, 7000, (("T01", 4000), ("T02", 3000)), (("R01", 1000),)),
        "退款表缺失": MonthlyReport(6000, 7000, (("T01", 4000), ("T02", 3000)), None),
        "金额一致": MonthlyReport(6000, 6000, (("T01", 4000), ("T02", 2000)), ()),
    }
    expected = {
        "重复交易": ("差额已对上", 1, ("重复交易 T02",)),
        "退款": ("差额已对上", 2, ("退款 R01",)),
        "退款表缺失": ("证据不足", 2, ()),
        "金额一致": ("金额一致", 0, ()),
    }
    fixed_calls = 0
    adaptive_calls = 0
    for name, report in cases.items():
        summary_only = reconcile(report, [])
        # 前两种设置用于检查：仅凭汇总和仅查交易，分别能解释哪些差额？
        check_duplicates = reconcile(report, [read_table(report, Tool.TRANSACTIONS)])
        # 后两种策略能读相同的两张表，每份月报最多调用两次。
        # 固定策略总是按顺序读完，提前停机策略会在证据齐全时结束。
        fixed_steps = [read_table(report, tool) for tool in (Tool.TRANSACTIONS, Tool.REFUNDS)]
        fixed = reconcile(report, fixed_steps)
        dynamic, steps = run_audit(report, budget=2)
        assert (dynamic.status, len(steps), dynamic.evidence) == expected[name], name
        assert fixed == dynamic, name  # 同时核对状态、差额、证据和缺少的表。
        fixed_calls += len(fixed_steps)
        adaptive_calls += len(steps)
        missing = f"，缺少{'、'.join(dynamic.missing)}" if dynamic.missing else ""
        print(
            f"{name}｜仅汇总 {summary_only.status}｜固定查重 {check_duplicates.status}"
            f"｜固定读两表与提前停机均为 {dynamic.status}{missing}"
            f"｜调用分别为 {len(fixed_steps)} 次、{len(steps)} 次"
        )
    assert (fixed_calls, adaptive_calls) == (8, 5)
    print(f"四份月报的判定和证据逐份相同。固定读两表共 {fixed_calls} 次，提前停机共 {adaptive_calls} 次。")

    partial, steps = run_audit(cases["退款"], budget=1)
    assert partial.remaining == 1000 and len(steps) == 1
    missing, _ = run_audit(cases["退款表缺失"], budget=2)
    assert missing.remaining == 1000 and missing.missing == ("退款明细",)

    repeats = (True, False, True, True)
    assert pass_all(repeats, 1) == 0.75 and pass_all(repeats, 2) == 0.5
    print(f"四次运行成功三次。单次通过 {pass_all(repeats, 1):.0%}，任取两次都通过 {pass_all(repeats, 2):.0%}")


if __name__ == "__main__":
    main()
