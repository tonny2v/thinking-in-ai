"""对历史日志中的同一批用户另做一次合成的随机试验，估计按分配的七日留存差。"""

from itertools import combinations
from random import Random

from exposure_log import load_log


def simulate_day7(cohorts):
    """模拟完整观察到的第七天回访。这个零效应场景里两种策略共享回访机制。"""
    outcome_rng = Random(73)
    outcomes = {}
    for user in sorted(cohorts):
        probability = 0.65 if cohorts[user] == "returning" else 0.40
        outcomes[user] = int(outcome_rng.random() < probability)
    return outcomes


def exact_randomization_test(outcomes, new_policy_users):
    """在每个人都不受策略影响的原假设下，枚举原设计允许的等人数分配。"""
    group_size = len(new_policy_users)
    assert len(outcomes) == 2 * group_size
    total_returns = sum(outcomes.values())
    observed_new = sum(outcomes[user] for user in new_policy_users)
    observed_gap = abs(2 * observed_new - total_returns)
    extreme = 0
    assignments = 0
    for candidate_group in combinations(outcomes, group_size):
        new_returns = sum(outcomes[user] for user in candidate_group)
        # 人数相等时，留存率差的分子就是两组回访人数之差。
        if abs(2 * new_returns - total_returns) >= observed_gap:
            extreme += 1
        assignments += 1
    return extreme, assignments


def main():
    # 历史数据只用于确定入组名单和入组前的用户分层，回访来自新试验。
    cohorts = {row.user: row.cohort for row in load_log()}
    users = sorted(cohorts)
    assert len(users) == 16
    assignment_rng = Random(2026)
    new_policy_users = set(assignment_rng.sample(users, len(users) // 2))
    old_policy_users = set(users) - new_policy_users
    outcomes = simulate_day7(cohorts)

    # ITT 按最初分配计数，分母包含全部入组用户。
    new_returns = sum(outcomes[user] for user in new_policy_users)
    old_returns = sum(outcomes[user] for user in old_policy_users)
    difference = new_returns / len(new_policy_users) - old_returns / len(old_policy_users)
    assert (new_returns, old_returns, difference) == (5, 7, -0.25)

    extreme, assignments = exact_randomization_test(outcomes, new_policy_users)
    assert (extreme, assignments) == (7326, 12870)
    print(f"D7 新策略 {new_returns}/8，旧策略 {old_returns}/8，差值 {difference*100:+.0f} 个百分点")
    print(f"随机化检验双侧 p = {extreme}/{assignments} = {extreme/assignments:.3f}")


if __name__ == "__main__":
    main()
