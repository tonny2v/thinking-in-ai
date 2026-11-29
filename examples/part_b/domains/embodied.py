"""二维积分系统的动作块学习与滚动重规划；无机械臂或真实仿真。"""

import torch
from torch import nn


def teacher_chunk(state, goal, horizon=4):
    # 简单积分动力学下，均分位移得到一段动作；只作可核对的教学目标。
    return ((goal - state) / horizon)[:, None].expand(-1, horizon, -1)


def main():
    torch.manual_seed(7)
    state, goal = torch.randn(320, 2), torch.randn(320, 2)
    target = teacher_chunk(state, goal)
    policy = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 8))
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.02)

    def prediction(s, g):
        return policy(torch.cat([s, g], -1)).reshape(-1, 4, 2)

    policy.eval()
    with torch.no_grad():
        before = (
            (prediction(state[256:], goal[256:]) - target[256:])
            .square()
            .mean()
            .item()
        )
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
    # 只执行第一步，再读取改变后的目标重规划；不是盲目执行整段旧计划。
    start, original_goal = torch.zeros(1, 2), torch.ones(1, 2)
    old_plan = teacher_chunk(start, original_goal)
    observed = start + old_plan[:, 0]
    new_goal = -torch.ones(1, 2)
    new_plan = teacher_chunk(observed, new_goal)
    assert not torch.equal(new_plan, old_plan)
    torch.testing.assert_close(observed + new_plan.sum(1), new_goal)
    print(
        f"embodied PASS: held-out toy action-chunk MSE {before:.4f}->{after:.4f}; execute-first/replan (not robot success rate)"
    )


if __name__ == "__main__":
    main()
