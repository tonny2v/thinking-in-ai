"""选择偏差、分布偏移的检测与重要性加权纠偏：在已知真值的合成数据上逐项核对。"""

import math

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

torch.set_num_threads(1)


def survey_ipw(seed=0, n=200_000):
    """6.1.1 的问卷例子放大到 n 人：MAR 下按组加权能还原，MNAR 下不能。"""
    rng = np.random.default_rng(seed)
    old = rng.random(n) < 0.5
    satisfied = rng.random(n) < np.where(old, 0.8, 0.4)
    truth = satisfied.mean()
    # MAR：回复概率只取决于可观测的老/新客户身份。
    p_mar = np.where(old, 0.5, 0.2)
    r = rng.random(n) < p_mar
    naive_mar = satisfied[r].mean()
    w = 1 / p_mar[r]
    ipw_mar = (w * satisfied[r]).sum() / w.sum()
    # MNAR：组内还取决于满意与否本身，组别权重无法补救。
    p_mnar = p_mar * np.where(satisfied, 1.0, 0.5)
    r = rng.random(n) < p_mnar
    w = 1 / p_mar[r]
    ipw_mnar = (w * satisfied[r]).sum() / w.sum()
    return truth, naive_mar, ipw_mar, ipw_mnar


def label_shift_bbse(seed=1, n=20_000):
    """标签偏移：p(x|y) 不变、先验改变；用源域混淆矩阵反解目标先验（BBSE）。"""
    rng = np.random.default_rng(seed)
    means = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1.7]])
    prior_s = np.array([0.6, 0.3, 0.1])
    prior_t = np.array([0.1, 0.3, 0.6])

    def draw(prior, m):
        y = rng.choice(3, size=m, p=prior)
        return means[y] + rng.normal(size=(m, 2)), y

    x_tr, y_tr = draw(prior_s, n)
    x_val, y_val = draw(prior_s, n)
    x_t, y_t = draw(prior_t, n)  # y_t 只用于评估
    clf = LogisticRegression().fit(x_tr, y_tr)
    # C[i, j] = P_s(预测 i, 真实 j)；目标域预测分布 mu = C w，w_j = q(j)/p(j)。
    c = confusion_matrix(clf.predict(x_val), y_val, labels=[0, 1, 2]).astype(float)
    c /= c.sum()
    mu = np.bincount(clf.predict(x_t), minlength=3) / len(x_t)
    w = np.clip(np.linalg.solve(c, mu), 0, None)
    prior_hat = w * prior_s
    prior_hat /= prior_hat.sum()
    # 先验校正：p_t(y|x) 正比于 w_y p_s(y|x)。
    proba = clf.predict_proba(x_t)
    acc_before = (proba.argmax(1) == y_t).mean()
    acc_after = ((proba * w).argmax(1) == y_t).mean()
    return prior_t, prior_hat, acc_before, acc_after


def binomial_upper_tail(k, n, p=0.5):
    """P(Binomial(n, p) >= k)，对数空间累加避免下溢。"""
    logs = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        + i * math.log(p) + (n - i) * math.log(1 - p)
        for i in range(k, n + 1)
    ]
    top = max(logs)
    return math.exp(top) * sum(math.exp(v - top) for v in logs)


def classifier_two_sample_test(source, target, seed=0):
    """把源/目标样本标成 0/1，留出一半测准确率；零假设下正确数服从 Binomial(n, 1/2)。"""
    rng = np.random.default_rng(seed)
    x = np.vstack([source, target])
    z = np.r_[np.zeros(len(source)), np.ones(len(target))]
    idx = rng.permutation(len(x))
    half = len(x) // 2
    tr, te = idx[:half], idx[half:]
    clf = LogisticRegression().fit(x[tr], z[tr])
    correct = int((clf.predict(x[te]) == z[te]).sum())
    return correct / len(te), binomial_upper_tail(correct, len(te))


def detection_demo(seed=2, n=5_000, d=10, delta=0.25):
    rng = np.random.default_rng(seed)
    source = rng.normal(size=(n, d))
    same = rng.normal(size=(n, d))
    shifted = rng.normal(size=(n, d))
    shifted[:, 0] += delta  # 只有一维均值移动 delta 个标准差
    return classifier_two_sample_test(source, same), classifier_two_sample_test(
        source, shifted
    )


def covariate_shift_risk(seed=3, n=5_000, mu=1.0):
    """协变量偏移：p(y|x) 不变，x 的分布从 N(0,1) 移到 N(mu,1)。
    用源域样本估计一个固定（设定错误的）线性模型在目标域上的风险。"""
    rng = np.random.default_rng(seed)

    def outcome(x):
        return x**2 + 0.3 * rng.normal(size=x.shape)

    x_s = rng.normal(size=n)
    y_s = outcome(x_s)
    coef = np.polyfit(x_s, y_s, 1)  # 线性模型拟合二次真值：误差随 x 变化
    loss_s = (np.polyval(coef, x_s) - y_s) ** 2
    x_big = rng.normal(mu, 1, size=1_000_000)
    true_risk = ((np.polyval(coef, x_big) - outcome(x_big)) ** 2).mean()
    naive = loss_s.mean()
    w_true = np.exp(mu * x_s - mu**2 / 2)  # N(mu,1)/N(0,1) 的密度比
    iw_true = (w_true * loss_s).mean()
    # 不知道密度时：用源/目标判别器的几率估计密度比。
    x_t = rng.normal(mu, 1, size=n)  # 目标域只有无标签的 x
    disc = LogisticRegression().fit(
        np.r_[x_s, x_t][:, None], np.r_[np.zeros(n), np.ones(n)]
    )
    p_t = disc.predict_proba(x_s[:, None])[:, 1]
    w_hat = p_t / (1 - p_t)  # 两侧样本量相等，先验比为 1
    iw_hat = (w_hat * loss_s).sum() / w_hat.sum()
    return true_risk, naive, iw_true, iw_hat


def effective_sample_size(w):
    return w.sum() ** 2 / (w**2).sum()


def ess_under_shift(seed=4, n=100_000, mus=(0.25, 0.5, 1.0, 1.5, 2.0, 3.0)):
    """密度比 w 的二阶矩 E_s[w^2] = exp(mu^2)，于是 ESS/n 约为 exp(-mu^2)。"""
    rng = np.random.default_rng(seed)
    rows = []
    for mu in mus:
        x = rng.normal(size=n)
        w = np.exp(mu * x - mu**2 / 2)
        rows.append((mu, effective_sample_size(w) / n, math.exp(-mu * mu)))
    return rows


def main():
    truth, naive_mar, ipw_mar, ipw_mnar = survey_ipw()
    print(f"问卷：真值 {truth:.3f}，MAR 下朴素 {naive_mar:.3f}，"
          f"按组 IPW {ipw_mar:.3f}；MNAR 下按组 IPW {ipw_mnar:.3f}")
    assert naive_mar - truth > 0.05
    assert abs(ipw_mar - truth) < 0.01
    assert ipw_mnar - truth > 0.05

    prior_t, prior_hat, acc0, acc1 = label_shift_bbse()
    print(f"标签偏移：目标先验 {prior_t}，BBSE 估计 {np.round(prior_hat, 3)}，"
          f"目标域准确率 {acc0:.3f} → 先验校正后 {acc1:.3f}")
    assert np.abs(prior_hat - prior_t).max() < 0.03
    assert acc1 > acc0 + 0.03

    (acc_same, p_same), (acc_shift, p_shift) = detection_demo()
    print(f"分类器两样本检验：无偏移 准确率 {acc_same:.3f} p={p_same:.3f}；"
          f"一维移动 0.25σ 准确率 {acc_shift:.3f} p={p_shift:.2g}")
    assert p_same > 0.05 and p_shift < 0.01

    true_risk, naive, iw_true, iw_hat = covariate_shift_risk()
    print(f"协变量偏移风险：目标真值 {true_risk:.3f}，源域平均 {naive:.3f}，"
          f"真密度比加权 {iw_true:.3f}，判别器估计加权 {iw_hat:.3f}")
    assert naive < 0.5 * true_risk
    assert abs(iw_true - true_risk) / true_risk < 0.15
    assert abs(iw_hat - true_risk) / true_risk < 0.15

    rows = ess_under_shift()
    for mu, ratio, theory in rows:
        print(f"  mu={mu:<4} ESS/n={ratio:.4f}  理论 exp(-mu^2)={theory:.4f}")
    for mu, ratio, theory in rows:
        if mu <= 1.5:
            assert abs(ratio / theory - 1) < 0.25
    assert rows[-1][1] > 5 * rows[-1][2]  # mu=3：重尾权重下样本 ESS 严重高估

    print(f"PASS truth={truth:.3f} ipw={ipw_mar:.3f} ctst_p={p_shift:.2g} "
          f"risk={true_risk:.3f} naive={naive:.3f} iw_hat={iw_hat:.3f} "
          f"ess(mu=1)={rows[2][1]:.3f}")


if __name__ == "__main__":
    main()
