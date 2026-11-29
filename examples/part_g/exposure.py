"""从共享日志数展示、点击与旧策略的覆盖范围。"""

from exposure_log import Exposure, load_log

COHORTS = ("returning", "new")
ITEMS = ("popular", "niche")


def exposure_counts(rows: tuple[Exposure, ...]) -> dict[tuple[str, str], tuple[int, int]]:
    """每组记录「展示次数、点击次数」。只统计日志中的实际展示。"""
    counts = {}
    for row in rows:
        key = (row.cohort, row.item)
        shown, clicked = counts.get(key, (0, 0))
        counts[key] = (shown + 1, clicked + row.clicked)
    return counts


def support_audit(rows: tuple[Exposure, ...]) -> None:
    # p_niche 是展示前的策略概率。未被选中的另一个选项也有概率。
    for cohort in COHORTS:
        group = [row for row in rows if row.cohort == cohort]
        for item in ITEMS:
            probabilities = [
                row.p_niche if item == "niche" else 1 - row.p_niche for row in group
            ]
            unsupported = sum(probability <= 0 for probability in probabilities)
            print(
                f"{cohort:9s} {item:7s} min_p={min(probabilities):.2f}"
                f" max_p={max(probabilities):.2f} 零概率请求={unsupported}"
            )


def always_niche_estimate(rows: tuple[Exposure, ...]) -> float:
    # 新策略给每条请求展示小众商品，必须在每种请求里都有旧策略支持。
    if any(row.p_niche <= 0 for row in rows):
        raise ValueError("旧策略对某些请求没有展示小众商品的机会")
    # 只有两种策略选中同一件商品时，日志的点击才能用于本次估计。
    weighted_clicks = sum(
        row.clicked / row.p_niche for row in rows if row.item == "niche"
    )
    return weighted_clicks / len(rows)


def main() -> None:
    rows = load_log()
    # 同一用户同一天只展示一件，两种商品都有候选资格。
    assert len(rows) == len({(row.day, row.user) for row in rows})
    print("日志前 4 行")
    for row in rows[:4]:
        print(row)

    counts = exposure_counts(rows)
    print("\n分组展示和点击")
    for cohort in COHORTS:
        for item in ITEMS:
            shown, clicked = counts[cohort, item]
            print(f"{cohort:9s} {item:7s} {clicked:2d}/{shown:2d} = {clicked / shown:.3f}")

    print("\n混合所有用户后直接从日志算点击率")
    for item in ITEMS:
        shown = sum(counts[cohort, item][0] for cohort in COHORTS)
        clicked = sum(counts[cohort, item][1] for cohort in COHORTS)
        print(f"{item:7s} {clicked:2d}/{shown:2d} = {clicked / shown:.3f}")

    print("\n旧策略的概率覆盖")
    support_audit(rows)
    print(f"总展示小众商品的逆概率估计: {always_niche_estimate(rows):.4f}")


if __name__ == "__main__":
    main()
