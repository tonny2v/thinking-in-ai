"""增强是不变性先验：保持标签的变换帮助小样本，破坏标签的变换把准确率推回随机；附 Mixup/CutMix 标签、SMOTE 越界与自训练的确认偏差。"""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(1)

LENGTH = 16


def make_ramps(n, rng):
    """长度 16 的循环信号：一段长 5 的斜坡放在随机位置，上升为类 1、下降为类 0，叠加噪声。"""
    y = rng.integers(0, 2, n)
    ramp = np.linspace(-1, 1, 5)
    x = np.zeros((n, LENGTH))
    for i in range(n):
        start = rng.integers(LENGTH)
        segment = ramp if y[i] == 1 else ramp[::-1]
        x[i, (start + np.arange(5)) % LENGTH] = segment
    return x + 0.3 * rng.normal(size=x.shape), y


def augment_shift(x, rng):
    # 循环平移：标签只看斜坡方向，与位置无关，所以这一变换保持标签。
    shifts = rng.integers(LENGTH, size=len(x))
    return np.stack([np.roll(row, s) for row, s in zip(x, shifts)])


def augment_reverse(x, rng):
    # 时间反转把上升变成下降：标签不再保持，增强在制造错标样本。
    flip = rng.random(len(x)) < 0.5
    out = x.copy()
    out[flip] = out[flip, ::-1]
    return out


def train_mlp(x, y, steps, seed, augment=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = torch.nn.Sequential(torch.nn.Linear(LENGTH, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    yt = torch.tensor(y)
    for _ in range(steps):
        xb = x if augment is None else augment(x, rng)
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(torch.tensor(xb, dtype=torch.float32)), yt)
        loss.backward()
        opt.step()
    return model


def accuracy(model, x, y):
    with torch.no_grad():
        pred = model(torch.tensor(x, dtype=torch.float32)).argmax(1).numpy()
    return float((pred == y).mean())


def mixup_loss(logits, y_a, y_b, lam):
    # 混合标签的交叉熵对目标是线性的，等于两份硬标签交叉熵的加权和。
    soft = lam * torch.nn.functional.one_hot(y_a, logits.shape[1]) + (1 - lam) * torch.nn.functional.one_hot(y_b, logits.shape[1])
    return -(soft * logits.log_softmax(1)).sum(1).mean()


def cutmix_box(height, width, lam, rng):
    """CutMix：框面积约为 (1−λ)HW，中心均匀落点，越界部分裁掉后按实际面积重算 λ。"""
    cut_h, cut_w = int(height * np.sqrt(1 - lam)), int(width * np.sqrt(1 - lam))
    cy, cx = rng.integers(height), rng.integers(width)
    y0, y1 = np.clip([cy - cut_h // 2, cy + cut_h // 2], 0, height)
    x0, x1 = np.clip([cx - cut_w // 2, cx + cut_w // 2], 0, width)
    lam_adjusted = 1 - (y1 - y0) * (x1 - x0) / (height * width)
    return (y0, y1, x0, x1), lam_adjusted


def smote(minority, n_new, k, rng):
    # 在少数类样本与其 k 个少数类近邻之间的线段上均匀取点。
    d = np.linalg.norm(minority[:, None] - minority[None], axis=2)
    np.fill_diagonal(d, np.inf)
    neighbors = np.argsort(d, axis=1)[:, :k]
    base = rng.integers(len(minority), size=n_new)
    pick = neighbors[base, rng.integers(k, size=n_new)]
    gap = rng.random((n_new, 1))
    return minority[base] + gap * (minority[pick] - minority[base])


def make_two_moons(n, rng, noise=0.12):
    y = rng.integers(0, 2, n)
    t = rng.random(n) * np.pi
    x = np.where(y[:, None] == 0,
                 np.c_[np.cos(t), np.sin(t)],
                 np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    return x + noise * rng.normal(size=x.shape), y


def rbf_features(x, centers, gamma=4.0):
    return np.exp(-gamma * np.square(x[:, None] - centers[None]).sum(2))


def self_train_logistic(x_lab, y_lab, x_unlab, threshold, rounds, centers):
    """每轮用当前模型给无标签样本打伪标签，只收下最大概率不低于阈值的样本重新训练。"""
    feats_lab, feats_unlab = rbf_features(x_lab, centers), rbf_features(x_unlab, centers)
    clf = LogisticRegression(C=10.0, max_iter=2000).fit(feats_lab, y_lab)
    for _ in range(rounds):
        prob = clf.predict_proba(feats_unlab)
        keep = prob.max(1) >= threshold
        clf = LogisticRegression(C=10.0, max_iter=2000).fit(
            np.vstack([feats_lab, feats_unlab[keep]]), np.concatenate([y_lab, prob[keep].argmax(1)]))
    return clf


def nearest_label(x_lab, y_lab, x):
    d = np.linalg.norm(x[:, None] - x_lab[None], axis=2)
    return y_lab[d.argmin(1)], d.min(1)


def self_train_nearest(x_lab, y_lab, x_unlab, fraction):
    """置信度取到已标注集的距离：每轮只给最近的 fraction 比例无标签点打标签，再并入已标注集。"""
    x_lab, y_lab, x_unlab = x_lab.copy(), y_lab.copy(), x_unlab.copy()
    while len(x_unlab):
        labels, dist = nearest_label(x_lab, y_lab, x_unlab)
        take = np.argsort(dist)[:max(1, int(fraction * len(x_unlab)))]
        x_lab, y_lab = np.vstack([x_lab, x_unlab[take]]), np.concatenate([y_lab, labels[take]])
        x_unlab = np.delete(x_unlab, take, axis=0)
    return x_lab, y_lab


def compare_self_training(n_draws):
    x_eval, y_eval = make_two_moons(4000, np.random.default_rng(2))
    centers = np.random.default_rng(3).uniform([-1.2, -0.8], [2.2, 1.3], size=(60, 2))
    rows = []
    for draw in range(n_draws):
        x_all, y_all = make_two_moons(1006, np.random.default_rng(10 + draw))
        lab = np.r_[np.flatnonzero(y_all == 0)[:3], np.flatnonzero(y_all == 1)[:3]]
        unlab = np.setdiff1d(np.arange(len(y_all)), lab)
        acc = lambda pred: float((pred == y_eval).mean())
        nn_sup = acc(nearest_label(x_all[lab], y_all[lab], x_eval)[0])
        nn_self = []
        for fraction in (0.02, 0.2):
            x_grow, y_grow = self_train_nearest(x_all[lab], y_all[lab], x_all[unlab], fraction)
            nn_self.append(acc(nearest_label(x_grow, y_grow, x_eval)[0]))
        lr_sup = acc(self_train_logistic(x_all[lab], y_all[lab], x_all[unlab], 1.1, 0, centers).predict(rbf_features(x_eval, centers)))
        lr_self = acc(self_train_logistic(x_all[lab], y_all[lab], x_all[unlab], 0.95, 10, centers).predict(rbf_features(x_eval, centers)))
        rows.append((nn_sup, *nn_self, lr_sup, lr_self))
    return np.array(rows)


def main():
    rng = np.random.default_rng(0)

    # 不变性：40 个训练样本，平移保持标签，反转破坏标签。
    x_train, y_train = make_ramps(40, rng)
    x_test, y_test = make_ramps(4000, rng)
    accs = {name: np.mean([accuracy(train_mlp(x_train, y_train, 400, seed, aug), x_test, y_test) for seed in range(3)])
            for name, aug in [("none", None), ("shift", augment_shift), ("reverse", augment_reverse)]}
    print("ramps n=40: test accuracy " + ", ".join(f"{k} {v:.3f}" for k, v in accs.items()))
    assert accs["shift"] > accs["none"] + 0.1
    assert accs["reverse"] < 0.6

    # Mixup：软标签交叉熵等于两份交叉熵按 λ 加权。
    logits = torch.randn(8, 5, generator=torch.Generator().manual_seed(0))
    y_a, y_b, lam = torch.arange(8) % 5, (torch.arange(8) + 2) % 5, 0.3
    ce = torch.nn.functional.cross_entropy
    torch.testing.assert_close(mixup_loss(logits, y_a, y_b, lam), lam * ce(logits, y_a) + (1 - lam) * ce(logits, y_b))

    # CutMix：越界裁剪后，标签权重仍等于真实粘贴面积。
    img_a, img_b = np.zeros((32, 32)), np.ones((32, 32))
    lam_requested, lam_used = [], []
    for _ in range(1000):
        lam = rng.random()
        (y0, y1, x0, x1), lam_adj = cutmix_box(32, 32, lam, rng)
        mixed = img_a.copy()
        mixed[y0:y1, x0:x1] = img_b[y0:y1, x0:x1]
        assert abs((1 - mixed.mean()) - lam_adj) < 1e-12
        lam_requested.append(lam)
        lam_used.append(lam_adj)
    drift = np.mean(lam_used) - np.mean(lam_requested)
    print(f"cutmix: mean requested lambda {np.mean(lam_requested):.3f}, mean area-adjusted {np.mean(lam_used):.3f}")
    assert drift > 0.05

    # SMOTE：少数类分成两簇，中间是多数类；k 越大，越多合成点落进多数类区域。
    minority = np.vstack([rng.normal([-3, 0], 0.5, (30, 2)), rng.normal([3, 0], 0.5, (30, 2))])
    in_majority = {}
    for k in (5, 40):
        synthetic = smote(minority, 3000, k, np.random.default_rng(k))
        in_majority[k] = float(np.mean(np.abs(synthetic[:, 0]) < 1.5))
    print(f"smote: share of synthetic points in majority band |x|<1.5: k=5 {in_majority[5]:.3f}, k=40 {in_majority[40]:.3f}")
    assert in_majority[5] < 0.02 and in_majority[40] > 0.1

    # 自训练：双月数据，每类 3 个标签、1000 个无标签样本，换 12 组标签各跑一次。
    rows = compare_self_training(12)
    nn_sup, nn_slow, nn_fast, lr_sup, lr_self = rows.mean(0)
    lr_up = int((rows[:, 4] > rows[:, 3] + 0.01).sum())
    lr_down = int((rows[:, 4] < rows[:, 3] - 0.01).sum())
    print(f"self-training, two moons, 6 labels, 12 draws: nearest-neighbour {nn_sup:.3f}, "
          f"admit 2%/round {nn_slow:.3f} (worst {rows[:, 1].min():.3f}), admit 20%/round {nn_fast:.3f} "
          f"(worst {rows[:, 2].min():.3f}); logistic-RBF tau=0.95 {lr_sup:.3f} -> {lr_self:.3f} (up {lr_up}, down {lr_down})")
    assert nn_slow > nn_sup + 0.1 and rows[:, 1].min() > 0.95
    assert nn_fast < nn_slow - 0.03
    assert lr_down > 0

    print(f"augmentation PASS: shift {accs['none']:.2f}->{accs['shift']:.2f}, reverse {accs['reverse']:.2f}; "
          f"smote k=40 majority share {in_majority[40]:.2f}; nearest-neighbour self-training {nn_sup:.2f}->{nn_slow:.2f}")


if __name__ == "__main__":
    main()
