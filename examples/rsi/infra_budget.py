"""以整数点积核对候选实现，再用给定的单设备时间计算回本次数。"""

from collections.abc import Callable
from math import ceil


Vector = tuple[int, ...]


def pair_prefix(left: Vector, right: Vector) -> int:
    # 教学输入保证两向量等长。成对处理会留下奇数长度的末项。
    total = 0
    for i in range(0, len(left) - 1, 2):
        total += left[i] * right[i] + left[i + 1] * right[i + 1]
    return total


def pair_with_tail(left: Vector, right: Vector) -> int:
    total = pair_prefix(left, right)
    if len(left) % 2:
        total += left[-1] * right[-1]
    return total


def check_outputs(candidate: Callable[[Vector, Vector], int]) -> bool:
    # 用已知参考计算覆盖空输入、奇偶长度和负数，整数结果可直接逐例比较。
    cases = [((), ()), ((-3,), (2,)), ((1, 2), (3, 4)), ((2, -1, 3), (4, 5, 6))]
    for left, right in cases:
        reference = sum(a * b for a, b in zip(left, right, strict=True))
        if candidate(left, right) != reference:
            return False
    return True


def end_to_end_seconds(original: float, kernel_before: float, kernel_after: float) -> float:
    # 假设单设备执行，目标内核完全位于串行关键路径，其他耗时保持原值。
    other_work = original - kernel_before
    return other_work + kernel_after


def main() -> None:
    assert not check_outputs(pair_prefix)
    if not check_outputs(pair_with_tail):
        raise AssertionError("补齐末项的候选未通过正确性检查")

    # 这些秒数用于手算。Python 点积只检验输出，未参与速度测量。
    original = 100
    improved = end_to_end_seconds(original, kernel_before=20, kernel_after=10)
    search_and_check = 180
    saving_per_run = original - improved
    break_even = ceil(search_and_check / saving_per_run)
    assert improved == 90 and break_even == 18
    assert break_even * saving_per_run == search_and_check
    assert 19 * saving_per_run - search_and_check == 10
    print(f"端到端 {original} → {improved} 秒，加速 {original / improved:.3f} 倍")
    print(f"搜索与验收共 {search_and_check} 设备秒，执行 {break_even} 次持平，19 次净省 10 设备秒")


if __name__ == "__main__":
    main()
