"""核对轨迹掩码及单步工具选择的奖励方向。"""

from math import exp, isclose


def trajectory_loss(actors: tuple[str, ...], token_losses: tuple[float, ...]) -> float:
    # 像示意图那样先保留一条完整轨迹，再只汇总策略实际生成的位置。
    return sum(loss for actor, loss in zip(actors, token_losses, strict=True) if actor == "model")


def updated_call_probability(logit: float, call_reward: float, answer_reward: float) -> float:
    # 这个单步玩具策略只能二选一：调用工具，或直接回答。
    p_call = 1 / (1 + exp(-logit))
    # 对期望奖励求 logit 的梯度，再用步长 1 做梯度上升。
    gradient = p_call * (1 - p_call) * (call_reward - answer_reward)
    return 1 / (1 + exp(-(logit + gradient)))


def main() -> None:
    actors = ("user", "model", "tool", "tool", "model")
    initial = trajectory_loss(actors, (0.1, 0.3, 0.2, 0.2, 0.5))
    changed_tool_losses = trajectory_loss(actors, (0.1, 0.3, 3.0, 8.0, 0.5))
    assert isclose(initial, 0.8) and initial == changed_tool_losses
    print(f"两条轨迹的模型位置损失合计 {initial:.2f}、{changed_tool_losses:.2f}")

    needs_evidence = updated_call_probability(0, 0.9, 0)
    has_evidence = updated_call_probability(0, 0.9, 1)
    assert needs_evidence > 0.5 > has_evidence
    print(f"一次更新后，需查表时的调用概率 {needs_evidence:.3f}，证据齐全时 {has_evidence:.3f}")


if __name__ == "__main__":
    main()
