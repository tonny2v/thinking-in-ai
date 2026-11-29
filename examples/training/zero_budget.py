"""在一套明确的混合精度 Adam 假设下，计算 4 卡的模型状态账本。"""

from fractions import Fraction


def state_bytes_per_parameter(ranks: int, stage: int):
    # 每参数：低精度权重 2 B、低精度梯度 2 B、主权重和两个 Adam 矩共 12 B。
    weights = Fraction(2, ranks if stage >= 3 else 1)
    gradients = Fraction(2, ranks if stage >= 2 else 1)
    optimizer = Fraction(12, ranks if stage >= 1 else 1)
    return weights, gradients, optimizer


def main() -> None:
    states = [state_bytes_per_parameter(4, stage) for stage in range(4)]
    assert [sum(row) for row in states] == [16, 7, Fraction(11, 2), 4]
    for stage, row in enumerate(states):
        print(stage, "权重 / 梯度 / 优化器 =", *(float(x) for x in row), "B/参数；合计", float(sum(row)))


if __name__ == "__main__":
    main()
