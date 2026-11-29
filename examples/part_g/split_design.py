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
    # 除时间外再约束新站点。预测当天只使用当时能读到的特征。
    test = [
        row for row in rows
        if row.station == held_out and row.day > cutoff and row.feature_ready <= row.day
    ]
    return train, test


def main() -> None:
    rows = [
        Reading("甲", 1, 1, 2),
        Reading("甲", 2, 2, 4),
        Reading("乙", 2, 2, 3),
        Reading("乙", 3, 3, 4),
        Reading("乙", 4, 5, 5),
    ]
    train, test = split_at(rows, cutoff=2, held_out="乙")
    assert train == [rows[0]] and test == [rows[3]]
    print("训练行", [(row.station, row.day) for row in train])
    print("测试行", [(row.station, row.day) for row in test])


if __name__ == "__main__":
    main()
