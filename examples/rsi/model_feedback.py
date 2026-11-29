"""在固定题目和验证器上，跟踪权重如何改变下一轮的采样分布。"""

from math import exp, isclose
from random import Random


def probability_of_addition(logit: float) -> float:
    return 1 / (1 + exp(-logit))


def sample_round(logit: float, rng: Random, size: int) -> list[tuple[bool, int]]:
    # 两条候选路线分别执行加法和减法，动作选择来自本轮策略。
    p_add = probability_of_addition(logit)
    traces = []
    for _ in range(size):
        used_addition = rng.random() < p_add
        answer = 3 + 4 if used_addition else 3 - 4
        traces.append((used_addition, answer))
    return traces


def fit_verified(logit: float, traces: list[tuple[bool, int]]) -> tuple[float, int]:
    # 验证器始终只核对结果是否为 7，保留通过的轨迹用于一次监督更新。
    accepted = [used_addition for used_addition, answer in traces if answer == 7]
    if not accepted:
        return logit, 0
    # 对伯努利动作，平均对数似然对 logit 的导数为平均动作值减 p。
    gradient = sum(accepted) / len(accepted) - probability_of_addition(logit)
    return logit + gradient, len(accepted)  # 学习率为 1。


def main() -> None:
    rng = Random(3)
    logit = 0.0
    for epoch, expected_count in enumerate((3, 4), start=1):
        before = probability_of_addition(logit)
        traces = sample_round(logit, rng, size=6)
        logit, accepted_count = fit_verified(logit, traces)
        after = probability_of_addition(logit)
        assert accepted_count == expected_count
        print(f"第 {epoch} 轮通过 {accepted_count}/6，下一轮加法概率 {before:.5f} → {after:.5f}")
    assert isclose(logit, 0.8775406687981454)
    assert isclose(probability_of_addition(logit), 0.7063123281484124)
    assert fit_verified(logit, [(False, -1)]) == (logit, 0)


if __name__ == "__main__":
    main()
