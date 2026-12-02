"""欠采样后的先验校正、难例挖掘的梯度集中，以及负采样分布决定学到的分数。"""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

torch.set_num_threads(1)


def make_rare_events(n, base_rate, rng):
    """二维高斯：正类均值 (1.5, 1.5)，负类均值 0，协方差都为单位阵。"""
    y = (rng.random(n) < base_rate).astype(int)
    x = rng.normal(size=(n, 2)) + 1.5 * y[:, None]
    return x, y


def undersample_negatives(x, y, beta, rng):
    # 正例全留，负例各自以概率 beta 留下。
    keep = (y == 1) | (rng.random(len(y)) < beta)
    return x[keep], y[keep]


def prior_correct(p_sample, beta):
    # 欠采样把几率比放大 1/beta 倍；乘回 beta 即还原，等价于 logit 加 ln(beta)。
    return beta * p_sample / (beta * p_sample - p_sample + 1)


def resample_vs_reweight(x, y, beta, rng):
    xs, ys = undersample_negatives(x, y, beta, rng)
    fitted = LogisticRegression(C=1e6, max_iter=1000).fit(xs, ys)
    weights = np.where(ys == 0, 1 / beta, 1.0)
    weighted = LogisticRegression(C=1e6, max_iter=1000).fit(xs, ys, sample_weight=weights)
    return fitted, weighted


def kish_effective_size(weights):
    return weights.sum() ** 2 / np.square(weights).sum()


def gradient_share_of_hardest(x, y, model, top_fraction):
    """逻辑回归每个样本对 logit 的梯度是 p−y；按损失排序，看最难的那部分占多少梯度范数。"""
    p = model.predict_proba(x)[:, 1]
    loss = -np.log(np.where(y == 1, p, 1 - p))
    grad = np.abs(p - y) * np.sqrt(1 + np.square(x).sum(1))
    order = np.argsort(-loss)
    k = int(top_fraction * len(y))
    return grad[order[:k]].sum() / grad.sum()


def ohem_step(model, x, y, keep):
    # OHEM：前向算全部样本的损失，只对损失最大的 keep 个反向传播。
    with torch.no_grad():
        losses = torch.nn.functional.binary_cross_entropy_with_logits(model(x).squeeze(1), y, reduction="none")
    hard = losses.topk(keep).indices
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x[hard]).squeeze(1), y[hard])
    loss.backward()


def train_logistic_torch(x, y, keep, steps, seed):
    torch.manual_seed(seed)
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    xt, yt = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(len(yt), (256,), generator=gen)
        opt.zero_grad()
        if keep is None:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(xt[idx]).squeeze(1), yt[idx])
            loss.backward()
        else:
            ohem_step(model, xt[idx], yt[idx], keep)
        opt.step()
    return model


def noise_distribution(counts, power):
    # word2vec 的噪声分布取一元频次的 0.75 次方；power=1 为原频次，0 为均匀。
    w = counts.astype(float) ** power
    return w / w.sum()


def make_contextual_clicks(n_ctx, n_items, rng):
    """每个上下文 c 下物品的点击分布 p(j|c)，物品整体流行度服从 Zipf。"""
    popularity = 1.0 / np.arange(1, n_items + 1) ** 1.1
    taste = rng.normal(scale=1.0, size=(n_ctx, n_items))
    logits = np.log(popularity)[None, :] + taste
    p_j_given_c = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return p_j_given_c


def in_batch_softmax_loss(scores, ctx, items, log_q):
    """批内负例：批里其余样本的正物品当作负例；log_q 不为 None 时做 logQ 修正。"""
    logits = scores[ctx][:, items]
    if log_q is not None:
        logits = logits - log_q[items][None, :]
    target = torch.arange(len(items))
    return torch.nn.functional.cross_entropy(logits, target)


def train_in_batch(p_j_given_c, p_ctx, log_q, steps, batch, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n_ctx, n_items = p_j_given_c.shape
    scores = torch.zeros(n_ctx, n_items, requires_grad=True)
    opt = torch.optim.Adam([scores], lr=0.05)
    cum = p_j_given_c.cumsum(1)
    log_q_t = None if log_q is None else torch.tensor(log_q, dtype=torch.float32)
    for _ in range(steps):
        ctx = rng.choice(n_ctx, size=batch, p=p_ctx)
        u = rng.random(batch)
        items = (u[:, None] > cum[ctx]).sum(1).clip(max=n_items - 1)
        opt.zero_grad()
        in_batch_softmax_loss(scores, torch.tensor(ctx), torch.tensor(items), log_q_t).backward()
        opt.step()
    return scores.detach().numpy()


def centered_error(learned, target_log):
    # softmax 分数在每个上下文内只确定到一个常数，比较前先各自去均值。
    a = learned - learned.mean(1, keepdims=True)
    b = target_log - target_log.mean(1, keepdims=True)
    return np.sqrt(np.mean(np.square(a - b)))


def streaming_frequency(item_stream, n_items, alpha):
    """Yi 等的流式估计：记下每个物品上次出现的步号 A 和平均间隔 B，出现概率估计为 1/B。"""
    last_step = np.zeros(n_items)
    gap = np.full(n_items, 1.0 / alpha)
    for step, batch_items in enumerate(item_stream, start=1):
        for j in np.unique(batch_items):
            gap[j] = (1 - alpha) * gap[j] + alpha * (step - last_step[j])
            last_step[j] = step
    return 1.0 / gap


def main():
    rng = np.random.default_rng(0)

    # 手算例：基率 1%，负例留 10%，采样后模型输出 0.5。
    hand = prior_correct(0.5, 0.1)
    assert abs(hand - 0.05 / 0.55) < 1e-12

    x, y = make_rare_events(400_000, 0.01, rng)
    x_test, y_test = make_rare_events(400_000, 0.01, rng)
    full = LogisticRegression(C=1e6, max_iter=1000).fit(x, y)
    fitted, weighted = resample_vs_reweight(x, y, 0.05, rng)
    p_full = full.predict_proba(x_test)[:, 1]
    p_raw = fitted.predict_proba(x_test)[:, 1]
    p_corr = prior_correct(p_raw, 0.05)
    p_w = weighted.predict_proba(x_test)[:, 1]
    auc_full, auc_raw = roc_auc_score(y_test, p_full), roc_auc_score(y_test, p_raw)
    print(f"undersample beta=0.05: test base rate {y_test.mean():.4f}; mean prob full {p_full.mean():.4f}, "
          f"raw {p_raw.mean():.4f}, corrected {p_corr.mean():.4f}, reweighted {p_w.mean():.4f}")
    print(f"  intercept full {full.intercept_[0]:.3f}, raw {fitted.intercept_[0]:.3f} "
          f"(raw+ln0.05={fitted.intercept_[0] + np.log(0.05):.3f}); slope full {full.coef_[0].round(3)}, raw {fitted.coef_[0].round(3)}")
    print(f"  AUC full {auc_full:.4f}, undersampled {auc_raw:.4f}")
    assert p_raw.mean() > 5 * y_test.mean()
    assert abs(p_corr.mean() / y_test.mean() - 1) < 0.1
    assert abs(p_w.mean() / y_test.mean() - 1) < 0.1
    assert abs(auc_full - auc_raw) < 0.005

    # 重加权的代价：负例权重 1/beta 时的 Kish 有效样本量。
    xs, ys = undersample_negatives(x, y, 0.05, np.random.default_rng(1))
    w = np.where(ys == 0, 1 / 0.05, 1.0)
    n_eff = kish_effective_size(w)
    print(f"  undersampled rows {len(ys)}, Kish effective size of reweighted set {n_eff:.0f} ({n_eff / len(ys):.2f} of rows)")
    assert n_eff < len(ys)

    # 难例：训练好的模型上，损失最高的 10% 样本拿走多少梯度。
    x_bal, y_bal = make_rare_events(100_000, 0.2, rng)
    model = LogisticRegression(C=1e6, max_iter=1000).fit(x_bal, y_bal)
    share = gradient_share_of_hardest(x_bal, y_bal, model, 0.1)
    print(f"hard examples: top 10% by loss carry {share:.1%} of gradient norm")
    assert share > 0.4

    # OHEM 只用难例更新：模型输出的平均概率偏离基率。
    plain = train_logistic_torch(x_bal, y_bal, None, 600, 0)
    ohem = train_logistic_torch(x_bal, y_bal, 32, 600, 0)
    x_eval, y_eval = make_rare_events(100_000, 0.2, np.random.default_rng(7))
    xe = torch.tensor(x_eval, dtype=torch.float32)
    with torch.no_grad():
        m_plain = torch.sigmoid(plain(xe)).mean().item()
        m_ohem = torch.sigmoid(ohem(xe)).mean().item()
        auc_plain = roc_auc_score(y_eval, plain(xe).squeeze(1).numpy())
        auc_ohem = roc_auc_score(y_eval, ohem(xe).squeeze(1).numpy())
    print(f"  base rate {y_eval.mean():.3f}; mean prob plain SGD {m_plain:.3f}, OHEM top-32/256 {m_ohem:.3f}; "
          f"AUC {auc_plain:.4f} vs {auc_ohem:.4f}")
    assert abs(m_plain - y_eval.mean()) < 0.02
    assert abs(m_ohem - y_eval.mean()) > 0.05

    # 负采样：Zipf 词频下，最高频 1% 的词在噪声分布里占多少。
    counts = np.round(1e6 / np.arange(1, 10_001)).astype(int) + 1
    shares = {pw: noise_distribution(counts, pw)[:100].sum() for pw in (1.0, 0.75, 0.0)}
    print("noise share of top-100 of 10k words: " + ", ".join(f"power {k}: {v:.3f}" for k, v in shares.items()))
    assert shares[1.0] > shares[0.75] > shares[0.0]

    # 批内负例：负例按物品流行度出现，不修正时学到 log p(j|c) − log p(j)。
    n_ctx, n_items = 8, 40
    p_jc = make_contextual_clicks(n_ctx, n_items, np.random.default_rng(3))
    p_ctx = np.full(n_ctx, 1 / n_ctx)
    p_j = p_ctx @ p_jc
    batch = 64
    q_in_batch = 1 - (1 - p_j) ** batch
    raw = train_in_batch(p_jc, p_ctx, None, 3000, batch, 0)
    corrected = train_in_batch(p_jc, p_ctx, np.log(p_j), 3000, batch, 0)
    err_raw = centered_error(raw, np.log(p_jc))
    err_corr = centered_error(corrected, np.log(p_jc))
    err_raw_pmi = centered_error(raw, np.log(p_jc) - np.log(p_j)[None, :])
    print(f"in-batch negatives: RMSE to log p(j|c) uncorrected {err_raw:.3f}, logQ-corrected {err_corr:.3f}; "
          f"uncorrected RMSE to log p(j|c)-log p(j) {err_raw_pmi:.3f}")
    assert err_corr < 0.5 * err_raw
    assert err_raw_pmi < 0.5 * err_raw

    # 流式频率估计：每步看到一个批次，估计物品出现在批次中的概率。
    stream_rng = np.random.default_rng(5)
    stream = [stream_rng.choice(n_items, size=batch, p=p_j) for _ in range(20_000)]
    est = streaming_frequency(stream, n_items, alpha=0.01)
    rel = np.abs(est / q_in_batch - 1)
    print(f"streaming frequency: median relative error {np.median(rel):.3f}, max over top-10 items {rel[:10].max():.3f}")
    assert np.median(rel) < 0.15

    print(f"sample_weighting PASS: corrected mean prob {p_corr.mean():.4f} vs base {y_test.mean():.4f}; "
          f"top-10% loss share {share:.2f}; logQ RMSE {err_raw:.2f}->{err_corr:.2f}")


if __name__ == "__main__":
    main()
