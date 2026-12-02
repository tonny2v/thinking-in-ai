"""特征交叉的三个可检验结论：显式交叉只记住见过的组合，分解交叉能推到没见过的组合，ReLU 网络学乘法代价高。"""

import numpy as np
import torch
from scipy import sparse
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

torch.set_num_threads(1)


def simulate_ctr(rng: np.random.Generator, n_users=200, n_items=200, rank=2,
                 n_pairs=4_000, per_pair=8, n_test=10_000):
    """点击概率含用户、物品偏置与一个秩 2 的用户×物品交互；训练只覆盖 10% 的组合。"""
    p = rng.normal(scale=1.0, size=(n_users, rank))
    q = rng.normal(scale=1.0, size=(n_items, rank))
    a, b = rng.normal(scale=0.5, size=n_users), rng.normal(scale=0.5, size=n_items)

    def draw(users, items):
        logit = -0.5 + a[users] + b[items] + 1.5 * (p[users] * q[items]).sum(1)
        return (rng.random(len(users)) < 1 / (1 + np.exp(-logit))).astype(float)

    pair_ids = rng.choice(n_users * n_items, size=n_pairs, replace=False)
    seen = np.zeros(n_users * n_items, bool)
    seen[pair_ids] = True
    train_pairs = np.repeat(pair_ids, per_pair)
    seen_test = rng.choice(pair_ids, size=n_test)
    unseen_pool = np.flatnonzero(~seen)
    unseen_test = rng.choice(unseen_pool, size=n_test)
    split = {}
    for name, pairs in (("train", train_pairs), ("seen", seen_test), ("unseen", unseen_test)):
        users, items = pairs // n_items, pairs % n_items
        split[name] = (users, items, draw(users, items))
    return split, n_users, n_items


def one_hot_design(users, items, n_users, n_items, with_cross):
    """用户、物品各一段 one-hot；with_cross 时再加一段“用户×物品”组合 one-hot。"""
    n = len(users)
    rows = np.repeat(np.arange(n), 3 if with_cross else 2)
    cols = [users, n_users + items]
    if with_cross:
        cols.append(n_users + n_items + users * n_items + items)
    cols = np.stack(cols, 1).ravel()
    width = n_users + n_items + (n_users * n_items if with_cross else 0)
    return sparse.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(n, width))


def explicit_cross_vs_additive(split, n_users, n_items):
    """逻辑回归：只有一阶项，或再加完整的组合 one-hot（Poly2 在两字段上的形式）。"""
    users, items, y = split["train"]
    result = {}
    for with_cross in (False, True):
        model = LogisticRegression(C=1.0, max_iter=2_000)
        model.fit(one_hot_design(users, items, n_users, n_items, with_cross), y)
        aucs = {}
        for name in ("seen", "unseen"):
            u, i, t = split[name]
            score = model.decision_function(one_hot_design(u, i, n_users, n_items, with_cross))
            aucs[name] = roc_auc_score(t, score)
        result["cross" if with_cross else "additive"] = (aucs, model)
    # 训练中从未出现的组合列，梯度只来自 L2 项，最优权重恰为 0。
    cross_w = result["cross"][1].coef_[0, n_users + n_items:]
    trained_pairs = np.unique(users * n_items + items)
    untouched = np.delete(cross_w, trained_pairs)
    return {k: v[0] for k, v in result.items()}, float(np.abs(untouched).max())


class FactorizationMachine(torch.nn.Module):
    """两字段 FM：偏置 + 一阶 + 用户向量与物品向量的内积。"""

    def __init__(self, n_users, n_items, k):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(1))
        self.wu = torch.nn.Embedding(n_users, 1)
        self.wi = torch.nn.Embedding(n_items, 1)
        self.vu = torch.nn.Embedding(n_users, k)
        self.vi = torch.nn.Embedding(n_items, k)
        for table in (self.wu, self.wi):
            torch.nn.init.zeros_(table.weight)
        for table in (self.vu, self.vi):
            torch.nn.init.normal_(table.weight, std=0.1)

    def forward(self, users, items):
        first = self.wu(users).squeeze(-1) + self.wi(items).squeeze(-1)
        return self.bias + first + (self.vu(users) * self.vi(items)).sum(-1)


def fit_fm(split, n_users, n_items, k=4, steps=400, weight_decay=1e-4):
    torch.manual_seed(0)
    users, items, y = (torch.as_tensor(v) for v in split["train"])
    model = FactorizationMachine(n_users, n_items, k)
    opt = torch.optim.Adam(model.parameters(), lr=0.05, weight_decay=weight_decay)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(users, items), y.float())
        loss.backward()
        opt.step()
    aucs = {}
    with torch.no_grad():
        for name in ("seen", "unseen"):
            u, i, t = split[name]
            aucs[name] = roc_auc_score(t, model(torch.as_tensor(u), torch.as_tensor(i)).numpy())
    return aucs


def tree_leaf_features(rng: np.random.Generator, n=30_000):
    """He 等 2014 的做法：把每棵提升树落入的叶子编号做 one-hot，交给逻辑回归。"""
    x = rng.uniform(-1, 1, size=(n, 4))
    both = (x[:, 0] > 0.2) & (x[:, 1] > 0.2)
    logit = -1.0 + 2.5 * both + 0.8 * x[:, 2]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    half = n // 2
    trees = GradientBoostingClassifier(n_estimators=30, max_leaf_nodes=8, random_state=0)
    trees.fit(x[:half], y[:half])
    leaves = trees.apply(x)[:, :, 0]
    encoder = OneHotEncoder(handle_unknown="ignore").fit(leaves[:half])
    leaf_lr = LogisticRegression(max_iter=2_000).fit(encoder.transform(leaves[:half]), y[:half])
    raw_lr = LogisticRegression().fit(x[:half], y[:half])
    test = slice(half, n)
    return {
        "LR raw": roc_auc_score(y[test], raw_lr.decision_function(x[test])),
        "trees only": roc_auc_score(y[test], trees.decision_function(x[test])),
        "LR + leaves": roc_auc_score(y[test], leaf_lr.decision_function(encoder.transform(leaves[test]))),
        "leaf columns": encoder.transform(leaves[:1]).shape[1],
    }


class CrossLayer(torch.nn.Module):
    """DCN-V2 式交叉层 x0 ⊙ (W x0 + b) + x0，后接线性读出。"""

    def __init__(self, d):
        super().__init__()
        self.mix = torch.nn.Linear(d, d)
        self.out = torch.nn.Linear(d, 1)

    def forward(self, x):
        return self.out(x * self.mix(x) + x).squeeze(-1)


def mlp(d, width):
    return torch.nn.Sequential(
        torch.nn.Linear(d, width), torch.nn.ReLU(),
        torch.nn.Linear(width, width), torch.nn.ReLU(),
        torch.nn.Linear(width, 1), torch.nn.Flatten(0),
    )


def fit_regressor(model, x, y, steps=1_500, lr=1e-2):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = (model(x) - y).square().mean()
        loss.backward()
        opt.step()
    return model


def relu_vs_cross(d=10, n_terms=10, n=2_000):
    """目标是 10 个随机两两乘积之和（仿 DCN-V2 §6 的 f3）。在 [-1,1] 内外分别测 RMSE。"""
    gen = torch.Generator().manual_seed(0)
    pairs = torch.randint(0, d, (n_terms, 2), generator=gen)
    weights = torch.randn(n_terms, generator=gen)

    def target(x):
        return (weights * x[:, pairs[:, 0]] * x[:, pairs[:, 1]]).sum(1)

    x_train = torch.rand(n, d, generator=gen) * 2 - 1
    x_in = torch.rand(n, d, generator=gen) * 2 - 1
    x_out = torch.rand(n, d, generator=gen) * 4 - 2
    y_train = target(x_train)
    scale = y_train.std().item()
    rows = []
    for name, model in (("cross", CrossLayer(d)), ("mlp-16", mlp(d, 16)), ("mlp-128", mlp(d, 128))):
        torch.manual_seed(0)
        model = fit_regressor(model, x_train, y_train)
        params = sum(p.numel() for p in model.parameters())
        with torch.no_grad():
            rmse_in = (model(x_in) - target(x_in)).square().mean().sqrt().item() / scale
            # 区间外目标的方差约为区间内的 16 倍，各自用本区间目标的标准差归一化。
            rmse_out = (model(x_out) - target(x_out)).square().mean().sqrt().item() / target(x_out).std().item()
        rows.append((name, params, rmse_in, rmse_out))
    return rows


def cross_param_counts(cardinalities, k, d_embed):
    """二阶显式交叉、FM、FFM 与一层 DCN/DCN-V2 的参数量（不含一阶项和嵌入以外的部分）。"""
    c = np.asarray(cardinalities, dtype=np.int64)
    n, f = int(c.sum()), len(c)
    poly2 = int((np.outer(c, c).sum() - (c * c).sum()) // 2)
    d = f * d_embed
    return {
        "poly2 cross weights": poly2,
        "FM factors": n * k,
        "FFM factors": n * (f - 1) * k,
        "DCN layer (w,b)": 2 * d,
        "DCN-V2 layer (W,b)": d * d + d,
    }


def main() -> None:
    rng = np.random.default_rng(0)
    split, n_users, n_items = simulate_ctr(rng)
    lr_aucs, untouched = explicit_cross_vs_additive(split, n_users, n_items)
    fm_aucs = fit_fm(split, n_users, n_items)
    for name, aucs in (("LR additive", lr_aucs["additive"]), ("LR + cross", lr_aucs["cross"]), ("FM k=4", fm_aucs)):
        print(f"{name:12s}: AUC seen pairs={aucs['seen']:.3f} unseen pairs={aucs['unseen']:.3f}")
    print(f"max |weight| of cross columns never seen in training: {untouched:.1e}")
    assert untouched < 1e-6
    assert lr_aucs["cross"]["seen"] > lr_aucs["additive"]["seen"] + 0.03
    assert abs(lr_aucs["cross"]["unseen"] - lr_aucs["additive"]["unseen"]) < 0.01
    assert fm_aucs["unseen"] > lr_aucs["cross"]["unseen"] + 0.05

    leaf = tree_leaf_features(rng)
    print("tree leaves: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in leaf.items()))
    assert leaf["LR + leaves"] > leaf["LR raw"] + 0.03

    rows = relu_vs_cross()
    for name, params, rmse_in, rmse_out in rows:
        print(f"{name:8s}: params={params:6d} relative RMSE in [-1,1]={rmse_in:.1e} in [-2,2]={rmse_out:.1e}")
    cross, small, big = rows
    assert cross[2] < 0.01 and cross[3] < 0.01, "交叉层应精确表示二阶多项式"
    assert small[2] > 10 * cross[2] and big[3] > 0.2 and big[3] > 3 * big[2], "ReLU 网络在训练区间外不能保持乘法结构"

    counts = cross_param_counts([10_000] * 26, k=16, d_embed=16)
    for name, value in counts.items():
        print(f"params {name:20s}: {value:,}")
    assert counts["poly2 cross weights"] == 325 * 10_000**2

    print(
        f"feature_crosses PASS: unseen-pair AUC LR+cross {lr_aucs['cross']['unseen']:.3f} vs FM {fm_aucs['unseen']:.3f}; "
        f"leaves {leaf['LR raw']:.3f}->{leaf['LR + leaves']:.3f}; "
        f"cross layer RMSE {cross[2]:.1e} vs MLP-128 {big[2]:.3f} (in) {big[3]:.3f} (out)"
    )


if __name__ == "__main__":
    main()
