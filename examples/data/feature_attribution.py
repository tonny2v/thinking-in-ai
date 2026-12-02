"""精确 Shapley 枚举、边际与条件置换重要性，以及不纯度重要性在零信号下的偏差。"""

from itertools import combinations
from math import factorial

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression

torch.set_num_threads(1)
SEED = 0


def exact_shapley(predict, x: np.ndarray, background: np.ndarray) -> np.ndarray:
    # 干预式价值函数 v(S)=E_b f(x_S, b_{~S})；对 2^d 个联盟逐一求值，d ≤ 6 时可行。
    d = x.shape[0]
    value = {}
    for size in range(d + 1):
        for subset in combinations(range(d), size):
            rows = background.copy()
            rows[:, list(subset)] = x[list(subset)]
            value[subset] = predict(rows).mean()
    phi = np.zeros(d)
    for j in range(d):
        others = [k for k in range(d) if k != j]
        for size in range(d):
            weight = factorial(size) * factorial(d - size - 1) / factorial(d)
            for subset in combinations(others, size):
                with_j = tuple(sorted(subset + (j,)))
                phi[j] += weight * (value[with_j] - value[subset])
    return phi


def correlated_data(n: int, rho: float, rng: np.random.Generator):
    # y 只由 x1、x3 生成；x2 与 x1 高度相关；x4、x5 为噪声。
    x = rng.standard_normal((n, 5))
    x[:, 1] = rho * x[:, 0] + np.sqrt(1 - rho**2) * x[:, 1]
    y = x[:, 0] + x[:, 2] + 0.3 * rng.standard_normal(n)
    return x, y


def conditional_permutation_importance(model, x, y, rho, rng, repeats=10):
    # 只打乱 x2 中不能由 x1 解释的残差，保持 (x1, x2) 的联合分布。
    base = np.mean((model.predict(x) - y) ** 2)
    residual = x[:, 1] - rho * x[:, 0]
    drops = []
    for _ in range(repeats):
        shuffled = x.copy()
        shuffled[:, 1] = rho * x[:, 0] + rng.permutation(residual)
        drops.append(np.mean((model.predict(shuffled) - y) ** 2) - base)
    return float(np.mean(drops))


def impurity_bias(rng: np.random.Generator):
    # Strobl 等 2007 的零假设设定：标签与五个特征都独立，特征取值个数不同。
    n = 120
    x = np.column_stack([
        rng.standard_normal(n),
        rng.integers(0, 2, n),
        rng.integers(0, 4, n),
        rng.integers(0, 10, n),
        rng.integers(0, 20, n),
    ]).astype(float)
    y = rng.integers(0, 2, n)
    x_test = np.column_stack([
        rng.standard_normal(4000),
        rng.integers(0, 2, 4000),
        rng.integers(0, 4, 4000),
        rng.integers(0, 10, 4000),
        rng.integers(0, 20, 4000),
    ]).astype(float)
    y_test = rng.integers(0, 2, 4000)
    forest = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1).fit(x, y)
    held_out = permutation_importance(forest, x_test, y_test, n_repeats=5, random_state=SEED, n_jobs=1)
    return forest.feature_importances_, held_out.importances_mean


def main() -> None:
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    rho = 0.95
    x, y = correlated_data(4000, rho, rng)
    x_test, y_test = correlated_data(2000, rho, rng)
    background = x[:100]

    # 线性模型的干预式 Shapley 有闭式解 beta_j (x_j - E x_j)，用它校验枚举。
    linear = LinearRegression().fit(x, y)
    for row in x_test[:5]:
        phi = exact_shapley(linear.predict, row, background)
        closed = linear.coef_ * (row - background.mean(axis=0))
        assert np.allclose(phi, closed, atol=1e-9)

    forest = RandomForestRegressor(
        n_estimators=60, max_features=2, min_samples_leaf=5, random_state=SEED, n_jobs=1
    ).fit(x, y)
    explained = x_test[:100]
    phis = np.array([exact_shapley(forest.predict, row, background) for row in explained])
    # 效率公理：各特征贡献之和等于 f(x) 减去背景上的平均预测。
    gap = forest.predict(explained) - forest.predict(background).mean()
    assert np.allclose(phis.sum(axis=1), gap, atol=1e-8)
    mean_abs_shap = np.abs(phis).mean(axis=0)

    marginal = permutation_importance(
        forest, x_test, y_test, scoring="neg_mean_squared_error", n_repeats=10, random_state=SEED, n_jobs=1
    ).importances_mean
    conditional_x2 = conditional_permutation_importance(forest, x_test, y_test, rho, rng)
    linear_shap = np.abs(linear.coef_ * (explained - background.mean(axis=0))).mean(axis=0)
    names = ["x1", "x2", "x3", "x4", "x5"]
    print("特征    线性系数  线性 mean|SHAP|  森林 mean|SHAP|  边际置换 ΔMSE")
    for j, name in enumerate(names):
        print(f"{name:4s} {linear.coef_[j]:9.3f} {linear_shap[j]:15.3f} {mean_abs_shap[j]:15.3f} {marginal[j]:14.3f}")
    print(f"x2 的条件置换 ΔMSE {conditional_x2:.3f}，测试 MSE {np.mean((forest.predict(x_test) - y_test) ** 2):.3f}")
    assert abs(linear.coef_[1]) < 0.05, "最小二乘几乎不给 x2 系数"
    assert mean_abs_shap[1] > 0.15 * mean_abs_shap[0], "森林把 x1 的一部分功劳分给了 x2"
    assert marginal[1] > 0.05 and conditional_x2 < 0.25 * marginal[1]

    impurity, held_out = impurity_bias(rng)
    labels = ["连续", "2 类", "4 类", "10 类", "20 类"]
    print("零信号下  " + "  ".join(f"{a}:{b:.3f}/{c:+.3f}" for a, b, c in zip(labels, impurity, held_out)))
    assert impurity[0] > impurity[4] > impurity[3] > impurity[2] > impurity[1]
    assert np.all(np.abs(held_out) < 0.02)

    print(
        f"关键数字：x2 线性系数 {linear.coef_[1]:.3f}、森林 mean|SHAP| {mean_abs_shap[1]:.3f}"
        f"（x1 为 {mean_abs_shap[0]:.3f}）、边际/条件置换 {marginal[1]:.3f}/{conditional_x2:.3f}；"
        f"零信号不纯度 连续 {impurity[0]:.3f} 对 二值 {impurity[1]:.3f}"
    )


if __name__ == "__main__":
    main()
