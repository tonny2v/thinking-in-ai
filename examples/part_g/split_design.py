"""按站点和时间切分，同步核对标签结算与特征可用时间。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Reading:
    station: str
    day: int
    feature_ready: int
    label_ready: int


def split_at(rows: list[Reading], cutoff: int, held_out: str):
    # 在切点冻结模型。已采集但尚未结算的标签也不能用于训练。
    train = [
        row for row in rows
        if row.station != held_out
        and row.day <= cutoff
        and row.label_ready <= cutoff
        and row.feature_ready <= row.day
    ]
    # 先按服务协议确定应预测的记录，特征迟到的行也占一个名额。
    target = [
        row for row in rows
        if row.station == held_out and row.day > cutoff
    ]
    return train, target


def main() -> None:
    rows = [
        Reading("甲", 1, 1, 2),
        Reading("甲", 2, 2, 4),
        Reading("乙", 2, 2, 3),
        Reading("乙", 3, 3, 4),
        Reading("乙", 4, 5, 5),
    ]
    train, target = split_at(rows, cutoff=2, held_out="乙")
    assert train == [rows[0]] and target == [rows[3], rows[4]]
    print("训练行", [(row.station, row.day) for row in train])

    # 假设模型收到所需特征时预报 18 度。逐条回放当日能否出分。
    forecasts = {}
    for row in target:
        if row.feature_ready <= row.day:
            forecasts[row] = 18
        else:
            print(f"{row.station}站第 {row.day} 天缺少预测，特征到第 {row.feature_ready} 天才可读")
    assert len(forecasts) == 1 and len(target) == 2
    print(f"按时出分 {len(forecasts)}/{len(target)}，覆盖率 {len(forecasts) / len(target):.0%}")

    # 第 5 天之后两条实测值均已核定。只有按时交付预测的行有可比较的误差。
    observed = {rows[3]: 20, rows[4]: 19}
    errors = [abs(value - observed[row]) for row, value in forecasts.items()]
    assert errors == [2]
    print(f"已出分记录的 MAE 为 {sum(errors) / len(errors):g} 度，分母为 {len(errors)} 条")


if __name__ == "__main__":
    main()
