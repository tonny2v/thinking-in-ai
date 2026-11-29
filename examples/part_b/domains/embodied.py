"""二维桌面取放仿真：动作时钟、示范聚合与绕障动作分布。"""

import torch
from torch import nn


HORIZON = 4
GOAL_MOVED_AT = 1
TASK_TICKS = 5
GOAL_RADIUS = 0.1


def teacher_chunk(state, goal, horizon=4):
    # 简单积分动力学下，均分位移得到一段动作；只作可核对的教学目标。
    return ((goal - state) / horizon)[:, None].expand(-1, horizon, -1)


def learn_action_chunks():
    torch.manual_seed(7)
    # 训练数据与保留集分别取不同的合成起点和目标。
    state, goal = torch.randn(320, 2), torch.randn(320, 2)
    target = teacher_chunk(state, goal)
    policy = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 8))
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.02)

    def prediction(s, g):
        return policy(torch.cat([s, g], -1)).reshape(-1, 4, 2)

    # 仅用保留集测量，评估时不更新权重。
    policy.eval()
    with torch.no_grad():
        before = (
            (prediction(state[256:], goal[256:]) - target[256:])
            .square()
            .mean()
            .item()
        )
    # 训练段只根据专家的位移块做监督回归。
    policy.train()
    for _ in range(100):
        loss = (
            (prediction(state[:256], goal[:256]) - target[:256]).square().mean()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    policy.eval()
    with torch.no_grad():
        after = (
            (prediction(state[256:], goal[256:]) - target[256:])
            .square()
            .mean()
            .item()
        )
    assert after < before
    print(f"chunk MLP: held-out action MSE {before:.4f}->{after:.4f}")


def speed_limited_chunk(state, goal):
    # 每个控制周期最多移动 1 个单位，抵达后余下指令为零。
    offset = goal - state
    distance = torch.linalg.vector_norm(offset)
    direction = offset / distance.clamp_min(1e-9)
    tick_distances = torch.arange(
        HORIZON + 1, dtype=state.dtype, device=state.device
    )
    waypoints = torch.minimum(tick_distances, distance)[:, None] * direction
    return torch.diff(waypoints, dim=0)


def rollout_replanning(execute_steps):
    if not 1 <= execute_steps <= HORIZON:
        raise ValueError("动作块至少执行一步，且不能超过预测长度")
    state = torch.zeros(2)
    initial_goal = torch.tensor([4.0, 0.0])
    moved_goal = torch.tensor([1.0, 4.0])
    trace = [state]
    plans = []

    for tick in range(TASK_TICKS):
        if tick % execute_steps == 0:
            # 只有重新规划时才读取当前目标，其他时刻从旧动作块取指令。
            observed_goal = moved_goal if tick >= GOAL_MOVED_AT else initial_goal
            chunk = speed_limited_chunk(state, observed_goal)
            plans.append(tick)
        state = state + chunk[tick % execute_steps]
        trace.append(state)

    # trace[t] 为执行第 t 步之前的位置，最后一项为本次任务结束位置。
    first_reply = next(tick for tick in plans if tick >= GOAL_MOVED_AT)
    return torch.stack(trace), first_reply - GOAL_MOVED_AT


def lateral_rollout(initial_error, gain):
    # 横向误差 e 是当前 y 坐标；沿 x 轴的移动由仿真固定。
    error = initial_error
    visited = []
    for _ in range(HORIZON):
        visited.append(error)
        action = -gain * error
        error = error + action
    return torch.cat(visited), error


def fit_lateral_gain(errors, expert_actions):
    # 解标量最小二乘 u = -g·e。秩为零时返回最小范数解 g = 0。
    return (torch.linalg.pinv(-errors[:, None]) @ expert_actions).squeeze()


def compare_behavior_cloning():
    # 横轴上没有横向误差，专家演示的横向动作始终为零。
    demo_errors = torch.zeros(32)
    demo_actions = -0.5 * demo_errors
    bc_gain = fit_lateral_gain(demo_errors, demo_actions)

    # 让初版策略访问有偏差的状态，请专家为每个访问点给出动作。
    train_offsets = torch.tensor([-0.8, -0.4, 0.4, 0.8])
    visited, _ = lateral_rollout(train_offsets, bc_gain)
    aggregate_errors = torch.cat([demo_errors, visited])
    aggregate_actions = torch.cat([demo_actions, -0.5 * visited])
    dagger_gain = fit_lateral_gain(aggregate_errors, aggregate_actions)

    # 用不同的初始偏差评估两种策略，训练未使用这些轨迹。
    test_offsets = torch.tensor([-0.60, -0.25, 0.25, 0.60])
    for label, gain, expected_recovered in [
        ("BC", bc_gain, 0),
        ("DAgger (one round)", dagger_gain, 4),
    ]:
        offline_mse = (-gain * demo_errors - demo_actions).square().mean()
        _, remaining = lateral_rollout(test_offsets, gain)
        recovered = int((remaining.abs() <= 0.05).sum())
        assert recovered == expected_recovered
        print(
            f"{label}: gain={gain:.2f}, demo MSE={offline_mse:.2f}, "
            f"mean final |e|={remaining.abs().mean():.4f}, "
            f"recovered={recovered}/{test_offsets.numel()}"
        )


def route_is_valid(actions):
    # 动作是位移增量；累加得到各段的起点和终点。
    positions = torch.cat([actions.new_zeros(1, 2), actions.cumsum(0)])
    center = actions.new_tensor([2.0, 0.0])
    segment = positions[1:] - positions[:-1]
    from_start = center - positions[:-1]
    fraction = (from_start * segment).sum(-1) / segment.square().sum(-1).clamp_min(1e-9)
    closest = positions[:-1] + fraction.clamp(0, 1)[:, None] * segment
    # 逐段找距圆心最近的点，避免只看端点而漏掉穿越障碍的直线。
    clear = (torch.linalg.vector_norm(closest - center, dim=-1) > 0.75).all()
    reached = torch.linalg.vector_norm(positions[-1] - actions.new_tensor([4.0, 0.0]))
    return bool(clear and reached <= GOAL_RADIUS)


def compare_action_modes():
    # 同一观测有两种等概率示范，上下路线都可绕开圆障碍。
    upper = torch.tensor([[1.0, 1.0], [1.0, 0.0], [1.0, 0.0], [1.0, -1.0]])
    lower = upper * torch.tensor([1.0, -1.0])
    routes = torch.stack([upper, lower])
    mean_route = routes.mean(dim=0)

    # 对预测路线和示范路线做独立的全枚举，算精确期望，无需随机采样。
    mean_mse = (mean_route - routes).square().mean()
    sampled_mse = (routes[:, None] - routes[None, :]).square().mean()
    mean_valid = route_is_valid(mean_route)
    valid_modes = sum(route_is_valid(route) for route in routes)

    torch.testing.assert_close(mean_mse, torch.tensor(0.25))
    torch.testing.assert_close(sampled_mse, torch.tensor(0.5))
    assert not mean_valid and valid_modes == 2
    print(f"mean: action MSE={mean_mse:.2f}, valid={int(mean_valid)}/1")
    print(f"two-mode: action MSE={sampled_mse:.2f}, valid={valid_modes}/2")


def main():
    # 用相同的仿真时长和成功半径比较改用新观察所需的时间。
    for execute_steps in [1, 2, 4]:
        trace, delay = rollout_replanning(execute_steps)
        final_error = torch.linalg.vector_norm(trace[-1] - torch.tensor([1.0, 4.0]))
        success = bool(final_error <= GOAL_RADIUS)
        assert delay == execute_steps - 1
        assert success == (execute_steps == 1)
        print(
            f"H={HORIZON}, K={execute_steps}: reaction={delay} ticks, "
            f"final error={final_error:.4f}, success={int(success)}"
        )

    learn_action_chunks()
    compare_behavior_cloning()
    compare_action_modes()
    print("embodied PASS")


if __name__ == "__main__":
    main()
