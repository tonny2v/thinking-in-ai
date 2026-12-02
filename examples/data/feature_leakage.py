"""特征泄露三例：窗口多算一天、在全量数据上选特征、线上缺失值补法与离线不一致。"""

import numpy as np
import torch
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(1)
SEED = 0


def simulate_purchases(n_users: int, n_days: int, rng: np.random.Generator):
    # 每个用户有固定的日购买概率；buys[u, d] 为第 d 天是否购买。
    propensity = rng.beta(1.0, 6.0, size=n_users)
    buys = rng.random((n_users, n_days)) < propensity[:, None]
    return buys.astype(float)


def window_count(buys: np.ndarray, day: int, window: int, inclusive: bool):
    # point-in-time 正确：只数预测日之前的 window 天。inclusive=True 把预测日本身也算进来。
    end = day + 1 if inclusive else day
    return buys[:, max(0, end - window):end].sum(axis=1)


def build_rows(buys: np.ndarray, days: range, inclusive: bool):
    feats, labels = [], []
    for day in days:
        feats.append(window_count(buys, day, window=7, inclusive=inclusive))
        labels.append(buys[:, day])
    return np.concatenate(feats)[:, None], np.concatenate(labels)


def online_counts(buys: np.ndarray, days: range, window: int = 7):
    # 线上实现：打分时读计数器，打完分才把当天事件写入，与离线 as-of join 各自独立实现。
    n_users = buys.shape[0]
    history = [[] for _ in range(n_users)]
    served = []
    for day in range(days.stop):
        if day in days:
            served.append([sum(1 for d in h if d >= day - window) for h in history])
        for u in np.flatnonzero(buys[:, day]):
            history[u].append(day)
    return np.asarray(served, dtype=float).reshape(-1, 1)


def time_leak_experiment(rng: np.random.Generator):
    buys = simulate_purchases(n_users=3000, n_days=40, rng=rng)
    train_days, test_days = range(10, 30), range(30, 40)
    result = {}
    for name, inclusive in (("pit", False), ("leaky", True)):
        x_tr, y_tr = build_rows(buys, train_days, inclusive)
        x_off, y_te = build_rows(buys, test_days, inclusive)
        model = LogisticRegression().fit(x_tr, y_tr)
        x_on = online_counts(buys, test_days)
        result[name] = (
            roc_auc_score(y_te, model.predict_proba(x_off)[:, 1]),
            roc_auc_score(y_te, model.predict_proba(x_on)[:, 1]),
            log_loss(y_te, model.predict_proba(x_off)[:, 1]),
            log_loss(y_te, model.predict_proba(x_on)[:, 1]),
        )
    x_pit, _ = build_rows(buys, test_days, inclusive=False)
    assert np.array_equal(x_pit, online_counts(buys, test_days)), "离线 as-of 与线上计数器不一致"
    return result


def selection_leak_experiment(rng: np.random.Generator):
    # 纯噪声：标签与 5000 个特征都独立。
    x = rng.standard_normal((60, 5000))
    y = np.repeat([0, 1], 30)
    rng.shuffle(y)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    selected = SelectKBest(f_classif, k=20).fit(x, y).transform(x)
    wrong = cross_val_score(LogisticRegression(), selected, y, cv=folds).mean()
    inside = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())
    right = cross_val_score(inside, x, y, cv=folds).mean()
    return wrong, right


def scaling_leak_experiment(rng: np.random.Generator):
    # 标准化不读标签：全量拟合与折内拟合的差别很小。
    x = rng.standard_normal((400, 10))
    y = (x[:, 0] + 0.5 * x[:, 1] + rng.standard_normal(400) > 0).astype(int)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    x_full = StandardScaler().fit_transform(x)
    full = cross_val_score(LogisticRegression(), x_full, y, cv=folds).mean()
    inside = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression()), x, y, cv=folds).mean()
    return full, inside


def serving_skew_experiment(rng: np.random.Generator):
    n = 20000
    x = rng.normal(3.0, 1.0, size=(n, 2))
    y = (x[:, 0] - x[:, 1] + rng.standard_normal(n) > 0).astype(int)
    missing = rng.random(n) < 0.1
    x_raw = x.copy()
    x_raw[missing, 0] = np.nan
    tr, te = slice(0, n // 2), slice(n // 2, n)
    fill = np.nanmean(x_raw[tr, 0])
    offline = np.where(np.isnan(x_raw), fill, x_raw)
    # 线上服务的补法写成了 0，训练侧用的是训练集均值。
    online = np.where(np.isnan(x_raw), 0.0, x_raw)
    model = LogisticRegression().fit(offline[tr], y[tr])
    auc_off = roc_auc_score(y[te], model.predict_proba(offline[te])[:, 1])
    auc_on = roc_auc_score(y[te], model.predict_proba(online[te])[:, 1])
    # 检测：把线上记录下来的特征与离线按同一键重算的特征逐行比对。
    skew_rate = np.mean(np.any(~np.isclose(online[te], offline[te]), axis=1))
    return auc_off, auc_on, skew_rate


def main() -> None:
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    leak = time_leak_experiment(rng)
    for name, (auc_off, auc_on, nll_off, nll_on) in leak.items():
        print(f"{name:5s} 离线 AUC {auc_off:.3f} 对数损失 {nll_off:.4f}  线上 AUC {auc_on:.3f} 对数损失 {nll_on:.4f}")
    assert leak["leaky"][0] > leak["pit"][0] + 0.1, "窗口多算一天应让离线 AUC 虚高"
    assert leak["leaky"][1] < leak["pit"][1] + 0.005, "上线后泄露特征不再带来增益"
    assert leak["leaky"][3] > leak["pit"][3], "泄露模型上线后概率更差"
    assert abs(leak["pit"][0] - leak["pit"][1]) < 1e-12

    wrong, right = selection_leak_experiment(rng)
    print(f"纯噪声上选 20/5000 个特征：先选后 CV 准确率 {wrong:.3f}，折内选择 {right:.3f}")
    assert wrong > 0.8 and 0.3 < right < 0.7

    full, inside = scaling_leak_experiment(rng)
    print(f"标准化：全量拟合 {full:.3f}，折内拟合 {inside:.3f}")
    assert abs(full - inside) < 0.01

    auc_off, auc_on, skew_rate = serving_skew_experiment(rng)
    print(f"缺失值补法不一致：离线 AUC {auc_off:.3f}，线上 AUC {auc_on:.3f}，逐行比对不一致率 {skew_rate:.3f}")
    assert auc_off - auc_on > 0.02 and 0.08 < skew_rate < 0.12

    print(
        f"关键数字：窗口泄露离线/线上 AUC {leak['leaky'][0]:.3f}/{leak['leaky'][1]:.3f}，"
        f"正确窗口 {leak['pit'][0]:.3f}；先选后 CV {wrong:.3f} 对 {right:.3f}；"
        f"补法不一致 AUC {auc_off:.3f}→{auc_on:.3f}"
    )


if __name__ == "__main__":
    main()
