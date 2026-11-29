"""用同一批已曝光商品，比较两套冻结的点击概率与不同人群占比下的 Brier 误差。"""

from collections import defaultdict
from math import isclose
from statistics import mean

if __package__:
    from .exposure_log import Exposure, click_probability, load_log
else:
    from exposure_log import Exposure, click_probability, load_log


def predict(model: str, exposure: Exposure) -> float:
    """两套规则都只读取曝光时已知的信息。A 按商品类型打分，B 始终给一半。"""
    if model == "A":
        return {"niche": 0.75, "popular": 0.40}[exposure.item]
    if model == "B":
        return 0.50
    raise ValueError(f"未知方案 {model}")


def brier_loss(model: str, exposure: Exposure) -> float:
    """每条已经展示的记录都能为两个预测打分，使用相同的实际点击标签。"""
    return (predict(model, exposure) - exposure.clicked) ** 2


def cohort_risks(model, rows):
    """先按入样前是否已有历史分组，再在每组内对曝光等权。"""
    losses = defaultdict(list)
    for row in rows:
        losses[row.cohort].append(brier_loss(model, row))
    return {cohort: mean(values) for cohort, values in losses.items()}


def reweighted_risk(risks, new_share):
    """固定组内误差，只改变目标分布中新用户曝光所占的比例。"""
    if not 0 <= new_share <= 1:
        raise ValueError("目标占比须在 0 与 1 之间")
    total = 0.0
    for cohort, weight in (("new", new_share), ("returning", 1 - new_share)):
        if weight > 0:
            if cohort not in risks:
                raise ValueError(f"目标包含 {cohort}，日志里缺少这组的误差")
            total += weight * risks[cohort]
    return total


def main():
    # 第 5 至 8 天是固定评测窗口，两个预测始终对同一行打分。
    rows = [row for row in load_log() if 5 <= row.day <= 8]
    observed_share = mean(row.cohort == "new" for row in rows)
    assert len(rows) == 64 and observed_share == 0.50
    risk_a = cohort_risks("A", rows)
    risk_b = cohort_risks("B", rows)

    # 在原始混合下，分组再加权应该精确还原逐行平均。
    original_a = reweighted_risk(risk_a, observed_share)
    original_b = reweighted_risk(risk_b, observed_share)
    assert isclose(original_a, mean(brier_loss("A", row) for row in rows))
    assert isclose(original_b, mean(brier_loss("B", row) for row in rows))

    # 第二种构成是假设的新客场景。组内误差、商品、标签和模型都沿用上面的数。
    target_a = reweighted_risk(risk_a, 0.90)
    target_b = reweighted_risk(risk_b, 0.90)
    assert original_a < original_b and target_a > target_b
    for cohort in ("returning", "new"):
        print(f"{cohort}: A={risk_a[cohort]:.6f}, B={risk_b[cohort]:.6f}")
        # 固定商品和用户组，分别读出生成概率、冻结预测和这一批样本的频率。
        niche = [row for row in rows if row.cohort == cohort and row.item == "niche"]
        clicks = sum(row.clicked for row in niche)
        truth = click_probability(cohort, "niche")
        prediction = predict("A", niche[0])
        print(f"  小众商品真值 {truth:.2f}，A 预测 {prediction:.2f}，样本点击 {clicks}/{len(niche)}")
    print(f"日志新客占比 {observed_share:.0%}: A={original_a:.6f}, B={original_b:.6f}")
    print(f"目标新客占比 90%: A={target_a:.6f}, B={target_b:.6f}")


if __name__ == "__main__":
    main()
