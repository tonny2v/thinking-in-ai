"""八天的合成曝光日志。每位活跃用户每天得到一次展示，只有展示的商品有点击标签。"""

from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Exposure:
    day: int
    user: int
    cohort: str
    item: str
    clicked: int
    p_niche: float


def click_probability(cohort: str, item: str) -> float:
    # 教学模拟器的生成参数，供评测结束后与样本频率核对。
    if item == "niche":
        return 0.75 if cohort == "returning" else 0.25
    return 0.40 if cohort == "returning" else 0.65


def load_log() -> tuple[Exposure, ...]:
    # 固定两条独立随机流，分别用于展示决策和展示后的点击。
    policy_rng = Random(17)
    click_rng = Random(105)
    rows = []
    for day in range(1, 9):
        # 后四位用户从第 5 天才进入日志。分组记录入样前是否已有历史。
        for user in range(12 if day <= 4 else 16):
            returning = user < 8
            cohort = "returning" if returning else "new"
            p_niche = 0.5 if returning else 0.25
            item = "niche" if policy_rng.random() < p_niche else "popular"

            # 两类用户对同一商品的响应不同。只生成本次实际展示的点击。
            p_click = click_probability(cohort, item)
            clicked = int(click_rng.random() < p_click)
            rows.append(Exposure(day, user, cohort, item, clicked, p_niche))
    return tuple(rows)
