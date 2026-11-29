"""在同一曝光日志中比较行、用户、时间切分及它们的历史可用性。"""

from collections import Counter
from random import Random

from exposure_log import Exposure, load_log

TRAIN_LAST_DAY = 4


def make_splits(rows: tuple[Exposure, ...]):
    keep_by_time = [row.day <= TRAIN_LAST_DAY for row in rows]
    early_users = sorted({row.user for row in rows if row.day <= TRAIN_LAST_DAY})
    # 从前四天已出现的人中按编号隔一个取一个，使三个训练集的行数相同。
    train_users = set(early_users[::2])
    train_indices = set(Random(7).sample(range(len(rows)), sum(keep_by_time)))
    masks = {
        "随机行": [index in train_indices for index in range(len(rows))],
        "用户不交": [row.user in train_users for row in rows],
        "按时间": keep_by_time,
    }
    for label, mask in masks.items():
        train = [row for row, keep in zip(rows, mask) if keep]
        test = [row for row, keep in zip(rows, mask) if not keep]
        yield label, train, test


def predict(train: list[Exposure], test: list[Exposure]) -> list[float]:
    # 只从本次训练集汇总。用户未见过时，回退到训练集的商品点击率。
    user_shown = Counter(row.user for row in train)
    user_clicked = Counter(row.user for row in train if row.clicked)
    item_shown = Counter(row.item for row in train)
    item_clicked = Counter(row.item for row in train if row.clicked)

    predictions = []
    for row in test:
        if row.user in user_shown:
            shown, clicked = user_shown[row.user], user_clicked[row.user]
        else:
            shown, clicked = item_shown[row.item], item_clicked[row.item]
        # 分子加 1，分母加 2，少量样本时把估计拉向一半。
        predictions.append((clicked + 1) / (shown + 2))
    return predictions


def mean_loss(losses: list[float]) -> str:
    # 没有该子群的得分时，明确输出「无样本」。
    return f"{sum(losses) / len(losses):.4f}" if losses else "无样本"


def report(label: str, train: list[Exposure], test: list[Exposure]) -> None:
    prediction = predict(train, test)
    # 一天内没有更细的时间戳。部署口径要求训练数据日期严格早于测试行。
    last_by_user = {row.user: row.day for row in sorted(train, key=lambda row: row.day)}
    last_train_day = max(last_by_user.values())
    warm, cold = [], []
    future_same_user = 0
    for row, probability in zip(test, prediction):
        loss = (probability - row.clicked) ** 2
        if row.user in last_by_user:
            warm.append(loss)
            future_same_user += last_by_user[row.user] > row.day
        else:
            cold.append(loss)
    early_test_count = sum(row.day <= last_train_day for row in test)
    print(f"{label}: 行 {len(train)}/{len(test)}，人数 {len(last_by_user)}/{len({r.user for r in test})}")
    print(f"  测试行见过/未见过用户: {len(warm)}/{len(cold)}")
    print(f"  同一用户未来训练行可见的测试行: {future_same_user}")
    print(f"  日期不晚于最后训练日的测试行: {early_test_count}")
    print(f"  Brier 全部/见过/未见过: {mean_loss(warm + cold)}/{mean_loss(warm)}/{mean_loss(cold)}")


def trace_prediction(train: list[Exposure], test: list[Exposure]) -> None:
    # 挑出一位在测试日之前、之后都留有训练行的用户，展示前视从何而来。
    for row in test:
        history = [old for old in train if old.user == row.user]
        prior = [old for old in history if old.day < row.day]
        if prior and any(old.day > row.day for old in history):
            print(f"随机行例: 第 {row.day} 天，用户 {row.user}，标签 {row.clicked}")
            print("  训练中该用户 (日期, 点击):", [(old.day, old.clicked) for old in history])
            print(f"  静态随机行预测: {predict(train, [row])[0]:.4f}")
            # 仅为说明预测输入，临时只保留观察当日以前的全局训练行。
            past_train = [old for old in train if old.day < row.day]
            print(f"  仅用更早历史的预测: {predict(past_train, [row])[0]:.4f}")
            break


def main() -> None:
    rows = load_log()
    for label, train, test in make_splits(rows):
        assert len(train) == 48 and len(test) == 64
        assert set(train).isdisjoint(test)
        if label == "用户不交":
            assert {row.user for row in train}.isdisjoint(row.user for row in test)
        if label == "按时间":
            assert max(row.day for row in train) < min(row.day for row in test)
        report(label, train, test)
        if label == "随机行":
            trace_prediction(train, test)


if __name__ == "__main__":
    main()
