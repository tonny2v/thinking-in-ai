"""用固定的教学数值核对环境返回位置不直接计入策略损失。"""

from math import isclose


def trajectory_loss(actors: tuple[str, ...], token_losses: tuple[float, ...]) -> float:
    # 像示意图那样先保留一条完整轨迹，再只汇总策略实际生成的位置。
    return sum(loss for actor, loss in zip(actors, token_losses, strict=True) if actor == "model")


def main() -> None:
    actors = ("user", "model", "tool", "tool", "model")
    initial = trajectory_loss(actors, (0.1, 0.3, 0.2, 0.2, 0.5))
    changed_tool_losses = trajectory_loss(actors, (0.1, 0.3, 3.0, 8.0, 0.5))
    assert isclose(initial, 0.8) and initial == changed_tool_losses
    print(f"两条轨迹的模型位置损失合计 {initial:.2f}、{changed_tool_losses:.2f}")


if __name__ == "__main__":
    main()
