"""特征编码的四个可检验结论：单调变换、缺失指示、目标编码泄露与哈希碰撞。"""

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import murmurhash3_32

torch.set_num_threads(1)


def auc_of(model, x_train, y_train, x_test, y_test):
    model.fit(x_train, y_train)
    return roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])


def monotone_transform(rng: np.random.Generator, n=20_000):
    """对数正态特征加一个正态特征：线性模型依赖尺度，树只依赖排序。"""
    income = rng.lognormal(mean=3.0, sigma=1.2, size=n)
    other = rng.normal(size=n)
    logit = 1.5 * (np.log(income) - 3.0) + other
    y = rng.random(n) < 1 / (1 + np.exp(-logit))
    half = n // 2
    raw, logged = income[:, None], np.log(income)[:, None]
    results = {}
    for name, x in (("raw", raw), ("log", logged)):
        both = np.column_stack([x, other])
        scaled = StandardScaler().fit(both[:half]).transform(both)
        results[name] = auc_of(
            LogisticRegression(), scaled[:half], y[:half], scaled[half:], y[half:]
        )
    # 同一棵树在原始值与取对数后的值上给出完全相同的训练集划分。
    tree_raw = DecisionTreeClassifier(max_depth=4, random_state=0).fit(raw[:half], y[:half])
    tree_log = DecisionTreeClassifier(max_depth=4, random_state=0).fit(logged[:half], y[:half])
    same = np.array_equal(tree_raw.apply(raw[:half]), tree_log.apply(logged[:half]))
    return results["raw"], results["log"], same


def missing_indicator(rng: np.random.Generator, n=40_000):
    """MNAR：数值越大越容易缺失。均值插补后，线性模型需要指示变量才能用上“缺失”本身。"""
    x = rng.normal(size=n)
    y = rng.random(n) < 1 / (1 + np.exp(-2.0 * x))
    missing = rng.random(n) < 1 / (1 + np.exp(-3.0 * (x - 0.5)))
    observed = np.where(missing, np.nan, x)
    half = n // 2
    mean = np.nanmean(observed[:half])
    imputed = np.where(missing, mean, observed)
    with_flag = np.column_stack([imputed, missing.astype(float)])
    auc_mean = auc_of(LogisticRegression(), imputed[:half, None], y[:half],
                      imputed[half:, None], y[half:])
    auc_flag = auc_of(LogisticRegression(), with_flag[:half], y[:half],
                      with_flag[half:], y[half:])
    # HGB 把 NaN 当作可以单独分到左或右的取值，不需要人工指示变量。
    auc_tree = auc_of(HistGradientBoostingClassifier(random_state=0),
                      observed[:half, None], y[:half], observed[half:, None], y[half:])
    return missing.mean(), auc_mean, auc_flag, auc_tree


def target_mean_encode(codes, y, n_levels, prior, smooth):
    """平滑目标编码：(类内正例数 + smooth·先验) / (类内样本数 + smooth)。"""
    count = np.bincount(codes, minlength=n_levels)
    positive = np.bincount(codes, weights=y, minlength=n_levels)
    return (positive + smooth * prior) / (count + smooth)


def kfold_target_encode(codes, y, n_levels, smooth, folds=5, seed=0):
    """交叉拟合：每一折用其余折的统计量编码，自己的标签不进入自己的特征。"""
    encoded = np.empty(len(codes))
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for fit_idx, enc_idx in splitter.split(codes, y):
        prior = y[fit_idx].mean()
        table = target_mean_encode(codes[fit_idx], y[fit_idx], n_levels, prior, smooth)
        encoded[enc_idx] = table[codes[enc_idx]]
    return encoded


def target_encoding_leak(rng: np.random.Generator, n_levels=2_000, n=24_000, smooth=1.0):
    """高基数类别（平均每类 6 行训练样本）加一个数值特征，比较三种目标编码。"""
    effect = rng.normal(scale=1.0, size=n_levels)
    codes = rng.integers(0, n_levels, size=n)
    x = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(effect[codes] + x)))).astype(float)
    half = n // 2
    tr, te = slice(0, half), slice(half, n)
    prior = y[tr].mean()
    full_table = target_mean_encode(codes[tr], y[tr], n_levels, prior, smooth)
    test_feature = full_table[codes[te]]
    encodings = {
        "in_sample": full_table[codes[tr]],
        "kfold": kfold_target_encode(codes[tr], y[tr], n_levels, smooth),
    }
    # 同样的折与平滑参数下，scikit-learn 的 TargetEncoder 给出逐行相同的编码。
    sk = TargetEncoder(target_type="binary", smooth=smooth, cv=5, shuffle=True, random_state=0)
    sk_train = sk.fit_transform(codes[tr, None], y[tr]).ravel()
    sk_test = sk.transform(codes[te, None]).ravel()
    matches_sklearn = np.allclose(sk_train, encodings["kfold"]) and np.allclose(sk_test, test_feature)
    report = {}
    for name, train_feature in encodings.items():
        train_x = np.column_stack([train_feature, x[tr]])
        test_x = np.column_stack([test_feature, x[te]])
        model = LogisticRegression().fit(train_x, y[tr])
        train_auc = roc_auc_score(y[tr], model.predict_proba(train_x)[:, 1])
        test_auc = roc_auc_score(y[te], model.predict_proba(test_x)[:, 1])
        report[name] = (train_auc, test_auc, model.coef_[0, 0])
    # 只用数值特征的基线：编码若不能超过它，类别信息就没有被用上。
    base = auc_of(LogisticRegression(), x[tr, None], y[tr], x[te, None], y[te])
    return report, base, matches_sklearn


def leave_one_out_constant(rng: np.random.Generator, n=1_000, smooth=1.0):
    """Prokhorenkova 等 §3.2 的反例：所有行同一类别，留一编码仍能完美分开训练标签。"""
    y = (rng.random(n) < 0.3).astype(float)
    prior = y.mean()
    loo = (y.sum() - y + smooth * prior) / (n - 1 + smooth)
    # loo 是 y 的严格递减函数，所以按 -loo 排序的 AUC 恰为 1。
    return roc_auc_score(y, -loo)


def hash_collisions(n_features=20_000, m=2**16, seed=0):
    """把 n 个不同特征名哈希进 m 个桶，数与他人共桶的特征比例，对照 1-(1-1/m)^(n-1)。"""
    buckets = np.array(
        [murmurhash3_32(f"user_{i}", seed=seed, positive=True) % m for i in range(n_features)]
    )
    occupancy = np.bincount(buckets, minlength=m)
    collided = (occupancy[buckets] > 1).mean()
    theory = 1 - (1 - 1 / m) ** (n_features - 1)
    return collided, theory


def signed_hash_inner_product(m=64, n_seeds=2_000, nnz=40):
    """带符号哈希（Weinberger 等 2009）对内积无偏；不带符号时碰撞只会往一个方向加。"""
    rng = np.random.default_rng(1)
    a = np.zeros(1000)
    b = np.zeros(1000)
    ids = rng.choice(1000, size=nnz, replace=False)
    a[ids] = rng.random(nnz)
    b[ids[: nnz // 2]] = rng.random(nnz // 2)
    b[rng.choice(np.setdiff1d(np.arange(1000), ids), size=nnz // 2, replace=False)] = rng.random(nnz // 2)
    truth = a @ b
    signed, unsigned = [], []
    for s in range(n_seeds):
        h = np.array([murmurhash3_32(i, seed=s, positive=True) % m for i in range(1000)])
        sign = np.array([1 if murmurhash3_32(i, seed=s + 10_000) >= 0 else -1 for i in range(1000)])
        signed.append(np.bincount(h, a * sign, m) @ np.bincount(h, b * sign, m))
        unsigned.append(np.bincount(h, a, m) @ np.bincount(h, b, m))
    return truth, np.mean(signed), np.std(signed) / np.sqrt(n_seeds), np.mean(unsigned)


def long_tail_vocabulary(rng: np.random.Generator, n_ids=1_000_000, n_train=500_000, n_test=100_000):
    """Zipf 流量下按最小频次截断词表：词表大小与测试流量的 OOV 比例。"""
    weights = 1 / np.arange(1, n_ids + 1) ** 1.05
    weights /= weights.sum()
    train = rng.choice(n_ids, size=n_train, p=weights)
    test = rng.choice(n_ids, size=n_test, p=weights)
    counts = np.bincount(train, minlength=n_ids)
    rows = []
    for min_count in (1, 5, 20):
        kept = counts >= min_count
        rows.append((min_count, int(kept.sum()), float((~kept[test]).mean())))
    return rows


def main() -> None:
    rng = np.random.default_rng(0)

    auc_raw, auc_log, same_tree = monotone_transform(rng)
    assert same_tree, "单调变换改变了树的训练集划分"
    assert auc_log > auc_raw + 0.01, (auc_raw, auc_log)
    print(f"scaling: LR AUC raw={auc_raw:.3f} log={auc_log:.3f}; tree leaves identical={same_tree}")

    miss_rate, auc_mean, auc_flag, auc_tree = missing_indicator(rng)
    assert auc_flag > auc_mean + 0.02, (auc_mean, auc_flag)
    assert abs(auc_tree - auc_flag) < 0.01, (auc_tree, auc_flag)
    print(f"missing (MNAR, rate={miss_rate:.3f}): mean-impute AUC={auc_mean:.3f} "
          f"+indicator={auc_flag:.3f} HGB-native-NaN={auc_tree:.3f}")

    report, base, matches_sklearn = target_encoding_leak(rng)
    in_tr, in_te, in_coef = report["in_sample"]
    kf_tr, kf_te, kf_coef = report["kfold"]
    for name, (tr_auc, te_auc, coef) in report.items():
        print(f"target-encoding {name:9s}: train AUC={tr_auc:.3f} test AUC={te_auc:.3f} coef={coef:.2f}")
    print(f"target-encoding baseline (numeric only): test AUC={base:.3f}")
    assert in_tr - in_te > 0.10, "样本内编码应当造成明显的训练/测试落差"
    assert kf_te > in_te + 0.01, "交叉拟合应当提高测试 AUC"
    assert abs(kf_tr - kf_te) < 0.03, "交叉拟合的训练 AUC 应接近测试 AUC"
    assert in_coef > 2 * kf_coef, "样本内编码让下游模型过度信任该特征"
    assert kf_te > base and matches_sklearn
    print(f"k-fold encoding identical to sklearn TargetEncoder: {matches_sklearn}")

    loo_auc = leave_one_out_constant(rng)
    assert loo_auc == 1.0
    print(f"leave-one-out on a constant category: train AUC={loo_auc:.3f}")

    collided, theory = hash_collisions()
    assert abs(collided - theory) < 0.01, (collided, theory)
    print(f"hashing n=20000 into m=2^16: collided fraction={collided:.4f} theory={theory:.4f}")

    truth, signed, se, unsigned = signed_hash_inner_product()
    assert abs(signed - truth) < 4 * se, (truth, signed, se)
    assert unsigned > truth + 10 * se
    print(f"inner product m=64: true={truth:.3f} signed mean={signed:.3f}±{se:.3f} unsigned mean={unsigned:.3f}")

    rows = long_tail_vocabulary(rng)
    for min_count, size, oov in rows:
        print(f"vocab min_count={min_count:2d}: size={size:7d} test OOV={oov:.3f}")
    assert rows[0][2] < rows[1][2] < rows[2][2] and rows[2][1] < rows[0][1] / 5

    print(
        f"feature_encoding PASS: log-vs-raw LR AUC {auc_raw:.3f}->{auc_log:.3f}; "
        f"indicator {auc_mean:.3f}->{auc_flag:.3f}; TE in-sample test {in_te:.3f} vs k-fold {kf_te:.3f}; "
        f"hash collided {collided:.4f}~{theory:.4f}"
    )


if __name__ == "__main__":
    main()
