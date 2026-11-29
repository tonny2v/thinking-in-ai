"""同一批预测按样本等权或按站点等权，复算两种评测结论。"""

from fractions import Fraction
from statistics import mean

# 误差为预测值与实测值之间的绝对差。两个模型使用同一批实测值。
ERRORS = {
    "站点甲": {"A": [1, 1, 1], "B": [2, 2, 2]},
    "站点乙": {"A": [6], "B": [3]},
}


def station_maes(model: str) -> dict[str, Fraction]:
    return {
        name: mean(Fraction(error) for error in station[model])
        for name, station in ERRORS.items()
    }


def measure(model: str) -> tuple[Fraction, Fraction]:
    # 按读数等权时，一条误差占一份。
    station_errors = [station[model] for station in ERRORS.values()]
    per_reading = mean(Fraction(error) for station in station_errors for error in station)

    # 按站点等权时，先在站内归约。Fraction 保留手算的分数。
    per_station = mean(station_maes(model).values())
    return per_reading, per_station


def main() -> None:
    a_reading, a_station = measure("A")
    b_reading, b_station = measure("B")
    assert (a_reading, b_reading) == (Fraction(9, 4), Fraction(9, 4))
    assert (a_station, b_station) == (Fraction(7, 2), Fraction(5, 2))
    print(f"逐读数 MAE，A={a_reading}，B={b_reading}")
    print(f"逐站点 MAE，A={a_station}，B={b_station}")

    # 服务约定是每站 MAE 至多 4 度。先逐站验收，再数达标站点。
    for model in ("A", "B"):
        errors = station_maes(model)
        failed = [name for name, mae in errors.items() if mae > 4]
        assert failed == (["站点乙"] if model == "A" else [])
        print(f"{model} 达标 {len(errors) - len(failed)}/{len(errors)}，最差站点 MAE {max(errors.values())} 度")


if __name__ == "__main__":
    main()
