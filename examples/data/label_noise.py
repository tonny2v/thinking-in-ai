"""标注一致性、类条件噪声的前向校正、置信学习找错标与弱监督标签模型：合成数据上逐项核对。"""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import cross_val_predict

torch.set_num_threads(1)


def cohen_kappa(table):
    """table[i, j]：标注者 A 给 i、B 给 j 的条目数。"""
    p = table / table.sum()
    p_o = np.trace(p)
    p_e = p.sum(1) @ p.sum(0)  # 两人各自边际分布独立时的偶然一致
    return (p_o - p_e) / (1 - p_e)


def fleiss_kappa(counts):
    """counts[i, k]：第 i 个条目被判为类 k 的人数，每条人数相同。"""
    r = counts.sum(1)[0]
    p_i = ((counts * (counts - 1)).sum(1)) / (r * (r - 1))
    p_k = counts.sum(0) / counts.sum()
    return (p_i.mean() - (p_k**2).sum()) / (1 - (p_k**2).sum())


def krippendorff_alpha_nominal(counts):
    """名义尺度 alpha（无缺失时也可每条人数不同）：1 - 观测不一致 / 期望不一致。"""
    m = counts.sum(1)
    keep = m >= 2  # 只有一人标注的条目不构成可比对
    counts, m = counts[keep], m[keep]
    # 一致矩阵 o[c, k]：每个条目内有序标注对按 1/(m-1) 计入
    o = np.einsum("ic,ik,i->ck", counts, counts, 1 / (m - 1))
    o -= np.diag((counts / (m - 1)[:, None]).sum(0))
    n_c = o.sum(1)
    n = n_c.sum()
    d_o = n - np.trace(o)
    d_e = (n * n - (n_c**2).sum()) / (n - 1)
    return 1 - d_o / d_e


def agreement_demo(seed=0):
    balanced = np.array([[45, 10], [10, 35]])
    skewed = np.array([[85, 5], [5, 5]])
    k_bal, k_skew = cohen_kappa(balanced), cohen_kappa(skewed)
    # 与 sklearn 对照：把列联表展开成逐条标注
    a, b = np.repeat([0, 0, 1, 1], skewed.ravel()), np.repeat([0, 1, 0, 1], skewed.ravel())
    assert abs(cohen_kappa_score(a, b) - k_skew) < 1e-12
    # 5 人标 400 条三类数据：各人以 0.8 概率给出真类，否则均匀乱选
    rng = np.random.default_rng(seed)
    truth = rng.choice(3, size=400, p=[0.5, 0.3, 0.2])
    noisy = np.where(rng.random((400, 5)) < 0.8, truth[:, None], rng.integers(0, 3, (400, 5)))
    counts = np.stack([(noisy == k).sum(1) for k in range(3)], 1)
    return k_bal, k_skew, fleiss_kappa(counts), krippendorff_alpha_nominal(counts)


def make_blobs(rng, n, prior, sep=1.0):
    means = sep * np.array([[0.0, 0.0], [2.5, 0.0], [1.25, 2.2]])
    y = rng.choice(3, size=n, p=prior)
    return means[y] + rng.normal(size=(n, 2)), y


def corrupt(rng, y, t):
    """按转移矩阵 t[i, j] = P(观测 j | 真实 i) 翻转标签。"""
    return np.array([rng.choice(len(t), p=t[k]) for k in y])


def train_softmax(x, y_noisy, t=None, epochs=300):
    """线性 softmax；给定 t 时做前向校正：损失作用在 T^T p(y|x) 上。"""
    x, y = torch.tensor(x, dtype=torch.float32), torch.tensor(y_noisy)
    lin = torch.nn.Linear(x.shape[1], 3)
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=epochs, line_search_fn="strong_wolfe")
    tt = None if t is None else torch.tensor(t, dtype=torch.float32)

    def closure():
        opt.zero_grad()
        p_clean = lin(x).softmax(-1)
        p_obs = p_clean if tt is None else p_clean @ tt  # 行向量右乘 T 即 T^T p
        loss = -torch.log(p_obs[torch.arange(len(y)), y] + 1e-12).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return lin


def estimate_t_anchor(proba_noisy, q=97):
    """Patrini 等式 (12)-(13)：对每类取 p(ỹ=i|x) 的第 q 百分位点附近的样本作锚点。"""
    t = np.zeros((3, 3))
    for i in range(3):
        cut = np.percentile(proba_noisy[:, i], q)
        anchor = np.argmin(np.abs(proba_noisy[:, i] - cut))
        t[i] = proba_noisy[anchor]
    return t / t.sum(1, keepdims=True)


def forward_correction_demo(seed=1, n=6_000):
    rng = np.random.default_rng(seed)
    prior = [0.4, 0.35, 0.25]
    t = np.array([[0.6, 0.4, 0.0], [0.0, 0.8, 0.2], [0.1, 0.0, 0.9]])  # 类条件、不对称
    x, y = make_blobs(rng, n, prior)
    y_noisy = corrupt(rng, y, t)
    x_te, y_te = make_blobs(rng, 20_000, prior)

    def accuracy(model):
        with torch.no_grad():
            pred = model(torch.tensor(x_te, dtype=torch.float32)).argmax(-1).numpy()
        return (pred == y_te).mean()

    plain = train_softmax(x, y_noisy)
    with torch.no_grad():
        proba = plain(torch.tensor(x, dtype=torch.float32)).softmax(-1).numpy()
    t_hat = estimate_t_anchor(proba)
    clean = train_softmax(x, y)
    return (accuracy(clean), accuracy(plain), accuracy(train_softmax(x, y_noisy, t)),
            accuracy(train_softmax(x, y_noisy, t_hat)), t_hat)


def confident_learning(proba, labels):
    """Northcutt 等式 (1)(2)：按类平均自信度设阈值，计数置信联合，返回非对角样本。"""
    k = proba.shape[1]
    thresholds = np.array([proba[labels == j, j].mean() for j in range(k)])
    above = proba >= thresholds
    has = above.any(1)
    # 多类过阈值时取概率最大的那一类（式 (1) 的碰撞处理）
    guess = np.where(above, proba, -1).argmax(1)
    joint = np.zeros((k, k), dtype=int)
    np.add.at(joint, (labels[has], guess[has]), 1)
    issues = has & (guess != labels)
    return joint, issues


def confident_learning_demo(seed=2, n=6_000):
    rng = np.random.default_rng(seed)
    t = np.array([[0.8, 0.2, 0.0], [0.0, 0.9, 0.1], [0.15, 0.0, 0.85]])
    x, y = make_blobs(rng, n, [0.4, 0.35, 0.25], sep=1.6)
    y_noisy = corrupt(rng, y, t)
    # 必须用样本外概率：模型见过的样本会把错标也拟合进去
    proba = cross_val_predict(LogisticRegression(), x, y_noisy, cv=4, method="predict_proba")
    joint, issues = confident_learning(proba, y_noisy)
    flipped = y_noisy != y
    baseline = proba.argmax(1) != y_noisy  # C_confusion：预测与给定标签不符即判错
    def pr(flag):
        hit = (flag & flipped).sum()
        return hit / flag.sum(), hit / flipped.sum(), int(flag.sum())
    return int(flipped.sum()), pr(issues), pr(baseline), joint


def dawid_skene_binary(votes, iters=50):
    """votes[i, j] ∈ {-1, 0, +1}，0 表示弃权。假设各标注函数在给定真标签下条件独立，
    每个函数一个准确率参数，用 EM 求后验 P(y=+1 | votes)。"""
    m = votes.shape[1]
    acc = np.full(m, 0.7)
    prior = 0.5
    fired = votes != 0
    for _ in range(iters):
        log_odds = np.log(prior / (1 - prior)) + (votes * np.log(acc / (1 - acc))).sum(1)
        post = 1 / (1 + np.exp(-log_odds))
        # 函数 j 投对的期望次数 / 投票次数
        agree = np.where(votes > 0, post[:, None], 1 - post[:, None])
        acc = np.clip((agree * fired).sum(0) / fired.sum(0), 0.51, 0.99)
        prior = post.mean()
    return post, acc


def weak_supervision_demo(seed=3, n=20_000):
    rng = np.random.default_rng(seed)
    y = np.where(rng.random(n) < 0.5, 1, -1)
    true_acc = np.array([0.92, 0.85, 0.65, 0.62, 0.60])
    coverage = np.array([0.3, 0.5, 0.9, 0.9, 0.9])

    def lf(acc, cov):
        vote = np.where(rng.random(n) < acc, y, -y)
        return np.where(rng.random(n) < cov, vote, 0)

    votes = np.stack([lf(a, c) for a, c in zip(true_acc, coverage)], 1)
    covered = (votes != 0).any(1)
    mv = np.sign(votes.sum(1))
    mv_acc = (mv[covered] == y[covered]).mean()  # 平票记为错
    post, acc_hat = dawid_skene_binary(votes)
    ds_acc = (np.where(post > 0.5, 1, -1)[covered] == y[covered]).mean()
    # 违反条件独立：最弱的函数复制三份（同一条规则被写了三遍）
    weak = votes[:, 4:5]
    dup = np.hstack([votes[:, :4], weak, weak, weak])
    post_dup, acc_dup = dawid_skene_binary(dup)
    dup_acc = (np.where(post_dup > 0.5, 1, -1)[covered] == y[covered]).mean()
    return true_acc, acc_hat, mv_acc, ds_acc, dup_acc, acc_dup


def main():
    k_bal, k_skew, fk, alpha = agreement_demo()
    print(f"一致性：均衡表 κ={k_bal:.3f}，偏斜表 κ={k_skew:.3f}（原始一致率都≥0.8）；"
          f"5 人三类 Fleiss κ={fk:.3f}，Krippendorff α={alpha:.3f}")
    assert abs(k_bal - 0.596) < 1e-3 and abs(k_skew - 0.444) < 1e-3
    assert abs(fk - alpha) < 0.01

    acc_clean, acc_plain, acc_fwd, acc_fwd_hat, t_hat = forward_correction_demo()
    print(f"前向校正：干净标签 {acc_clean:.3f}，噪声标签直接训练 {acc_plain:.3f}，"
          f"已知 T 校正 {acc_fwd:.3f}，锚点估计 T 校正 {acc_fwd_hat:.3f}")
    print("  估计的 T：", np.round(t_hat, 2).tolist())
    assert acc_fwd > acc_plain + 0.03
    assert abs(acc_fwd - acc_clean) < 0.02

    n_err, (cl_p, cl_r, cl_n), (base_p, base_r, base_n), joint = confident_learning_demo()
    print(f"置信学习：实际错标 {n_err} 条；CL 标出 {cl_n} 条，精确率 {cl_p:.3f} 召回率 {cl_r:.3f}；"
          f"argmax 基线标出 {base_n} 条，精确率 {base_p:.3f} 召回率 {base_r:.3f}")
    print("  置信联合（行=给定标签，列=推断真标签）：", joint.tolist())
    assert cl_p > base_p + 0.15 and cl_p > 0.9
    assert abs(cl_n - n_err) < abs(base_n - n_err)

    true_acc, acc_hat, mv_acc, ds_acc, dup_acc, acc_dup = weak_supervision_demo()
    print(f"弱监督：多数投票 {mv_acc:.3f}，Dawid–Skene {ds_acc:.3f}；"
          f"估计准确率 {np.round(acc_hat, 3).tolist()}（真值 {true_acc.tolist()}）")
    print(f"  最弱函数复制三份后 Dawid–Skene {dup_acc:.3f}，"
          f"估计准确率 {np.round(acc_dup, 3).tolist()}")
    assert ds_acc > mv_acc + 0.02
    assert np.abs(acc_hat - true_acc).max() < 0.02
    assert dup_acc < ds_acc and acc_dup[4] > true_acc[4] + 0.05

    print(f"PASS kappa_skew={k_skew:.3f} fwd={acc_fwd:.3f} plain={acc_plain:.3f} "
          f"cl_precision={cl_p:.3f} ds={ds_acc:.3f} mv={mv_acc:.3f} ds_dup={dup_acc:.3f}")


if __name__ == "__main__":
    main()
