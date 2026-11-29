"""用冻结的合成任务比较两个候选提议器，按任务设置同样的试验预算。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Trial:
    solved: bool
    attempts: int


def evaluate(order: tuple[int, ...], target: int, budget: int) -> Trial:
    # 教学验证器只有一个合格配置。提议器只给出尝试次序，不能读取 target。
    for attempt, candidate in enumerate(order[:budget], start=1):
        if candidate == target:
            return Trial(True, attempt)
    return Trial(False, min(budget, len(order)))


def compare(orders: tuple[tuple[int, ...], ...], tasks: tuple[int, ...], budget: int):
    # 同一个验证器、同一批任务与预算。失败时也计入已经做过的尝试。
    for order in orders:
        results = [evaluate(order, target, budget) for target in tasks]
        yield sum(result.solved for result in results), sum(result.attempts for result in results)


def main() -> None:
    original = tuple(range(1, 9))
    even_first = (2, 4, 6, 8, 1, 3, 5, 7)
    orders = (original, even_first)
    # 开发任务中的两个正确配置都是偶数，据此提出一个改动并冻结两个提议器。
    development = (4, 8)
    assert list(compare(orders, development, 3)) == [(0, 6), (1, 5)]

    held_out = (2, 3, 6, 7)
    for budget in (1, 3, 8):
        base, candidate = compare(orders, held_out, budget)
        print(f"预算 {budget} 次：原版通过 {base[0]}/4、花 {base[1]} 次；"
              f"新版通过 {candidate[0]}/4、花 {candidate[1]} 次。")
    assert list(compare(orders, held_out, 3)) == [(2, 11), (2, 10)]
    assert [evaluate(even_first, t, 3).solved for t in held_out] == [True, False, True, False]
    assert list(compare(orders, held_out, 8)) == [(4, 18), (4, 18)]


if __name__ == "__main__":
    main()
