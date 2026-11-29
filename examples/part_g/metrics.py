"""用同四条预测比较平均损失、尾部误差与阈值下的实际代价。"""

from statistics import mean


def regression_metrics(errors: list[int]) -> tuple[float, float, int]:
    # MAE 对绝对差取平均，RMSE 先平方再开根，放大少数大偏差。
    return mean(abs(e) for e in errors), mean(e * e for e in errors) ** 0.5, max(map(abs, errors))


def alarm_cost(scores: list[float], labels: list[int], threshold: float, *, miss_cost: int) -> int:
    # 每次误报记 1 次代价，漏报按任务给出的代价计数。
    cost = 0
    for score, label in zip(scores, labels, strict=True):
        alarm = score >= threshold
        if label and not alarm:
            cost += miss_cost
        elif alarm and not label:
            cost += 1
    return cost


def main() -> None:
    a = regression_metrics([0, 0, 0, 8])
    b = regression_metrics([2, 2, 2, 2])
    assert a == (2, 4, 8) and b == (2, 2, 2)
    scores = [0.9, 0.6, 0.4, 0.1]
    labels = [1, 0, 1, 0]
    costs = [alarm_cost(scores, labels, t, miss_cost=5) for t in (0.5, 0.35)]
    assert costs == [6, 1]
    print(f"MAE、RMSE、最大绝对误差，A={a}，B={b}")
    print(f"阈值 0.50 和 0.35 的代价：{costs}")


if __name__ == "__main__":
    main()
