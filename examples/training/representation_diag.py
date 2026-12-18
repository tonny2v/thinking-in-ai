"""表示诊断：秩家族、内在维数、注意力与类别坍缩、死单元、注意力熵与 sink、CKA 的离群维度陷阱，全部在 CPU 上核对。"""

import math

import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)


def capture(model, kind):
    """给每个 kind 类型的子模块挂前向 hook，输出按调用顺序存进列表；返回列表与拆钩函数。"""
    outputs = []
    handles = [m.register_forward_hook(lambda m, i, o: outputs.append(o.detach()))
               for m in model.modules() if isinstance(m, kind)]
    return outputs, lambda: [h.remove() for h in handles]


def plain_mlp(depth, width, gain2):
    """无偏置、无归一化的 ReLU 全连接堆叠，Var[w] = gain2 / fan_in（gain2=2 为 He 初始化）。"""
    layers = []
    for _ in range(depth):
        linear = nn.Linear(width, width, bias=False)
        nn.init.normal_(linear.weight, std=math.sqrt(gain2 / width))
        layers += [linear, nn.ReLU()]
    return nn.Sequential(*layers)


def he_layer_outputs(depth=50, width=256):
    """He 初始化的 50 层 ReLU 网络，512 个标准高斯输入，返回每个线性层的输出（预激活）。"""
    torch.manual_seed(2)
    model = plain_mlp(depth, width, 2.0)
    outputs, remove = capture(model, nn.Linear)
    with torch.no_grad():
        model(torch.randn(512, width))
    remove()
    return outputs


def spectrum(z):
    """float64 下的奇异值，降序。"""
    return torch.linalg.svdvals(z.double())


def effective_rank(z):
    """Roy & Vetterli 2007 定义 1：p_k = σ_k / Σσ，erank = exp(H(p))；RankMe 同此口径，σ 不平方。"""
    p = spectrum(z)
    p = p / p.sum()
    return torch.exp(-(p * p.clamp_min(1e-300).log()).sum()).item()


def stable_rank(z):
    """‖Z‖_F² / ‖Z‖_2²（Rudelson & Vershynin），即 σ² 分布的 exp(H_∞)。"""
    s = spectrum(z)
    return (s.square().sum() / s[0] ** 2).item()


def participation_ratio(z):
    """(Σλ)² / Σλ²，λ = σ²；对列中心化后的 Z 就是协方差特征值，即 σ² 分布的 exp(H_2)。"""
    lam = spectrum(z).square()
    return (lam.sum() ** 2 / lam.square().sum()).item()


def with_spectrum(singular_values, n=64):
    """用两个随机正交矩阵夹住给定奇异值，造出谱已知的 n×n 矩阵。"""
    torch.manual_seed(4)
    u = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))[0]
    v = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))[0]
    s = torch.zeros(n, dtype=torch.float64)
    s[:len(singular_values)] = torch.tensor(singular_values, dtype=torch.float64)
    return u @ torch.diag(s) @ v.T


def twonn(x, discard=0.1):
    """Facco 等 2017 的 TwoNN：μ = r₂/r₁ 服从 Pareto(d)，对 (log μ, −log(1−F_emp)) 拟合过原点直线，丢弃 μ 最大的 10%。"""
    dist = torch.cdist(x, x)
    dist.fill_diagonal_(float("inf"))
    r = dist.topk(2, largest=False).values
    mu = (r[:, 1] / r[:, 0]).sort().values
    n = len(mu)
    keep = int(n * (1 - discard))
    cdf = torch.arange(1, n + 1, dtype=torch.float64) / n
    u, v = mu.log()[:keep], -torch.log(1 - cdf[:keep])
    return ((u * v).sum() / (u * u).sum()).item()


def pca_dim(x, frac=0.9):
    """线性维数的对照：解释 frac 方差所需的主成分个数。"""
    lam = torch.linalg.svdvals(x - x.mean(0)) ** 2
    return int((torch.cumsum(lam, 0) / lam.sum() < frac).sum()) + 1


def manifold_samples(n=2000, d=5, ambient=200, noise=0.3):
    """内在维数已知（d=5）的三组点：平坦子空间、弯曲流形、弯曲流形加各向同性噪声，都嵌在 200 维里。"""
    g = torch.Generator().manual_seed(9)
    u = torch.rand(n, d, generator=g, dtype=torch.float64) * 2 * math.pi
    flat = u @ torch.randn(d, ambient, generator=g, dtype=torch.float64)
    r1 = torch.randn(d, ambient, generator=g, dtype=torch.float64)
    r2 = torch.randn(ambient, ambient, generator=g, dtype=torch.float64) / math.sqrt(ambient)
    curved = torch.sin(0.5 * u @ r1) @ r2
    noisy = curved + noise * torch.randn(n, ambient, generator=g, dtype=torch.float64)
    return {"平坦 5 维": flat, "弯曲 5 维": curved, f"弯曲+噪声 {noise}": noisy}


def attention_stack(branch_scale, pre_ln=False, depth=48, T=64, d=128):
    """branch_scale=None 为纯注意力（无残差）；否则 x ← x + branch_scale·Attn(h)，h 为 x 或 LayerNorm(x)。

    没有 MLP；pre_ln=False 时也没有任何归一化，‖X‖ 与注意力 logit 可以无界增长。
    """
    torch.manual_seed(5)
    x = torch.randn(T, d)
    log = {"erank": [effective_rank(x)], "centered": [effective_rank(x - x.mean(0))],
           "residual": [1.0], "norm": [x.norm().item()], "max_logit": [0.0]}
    for _ in range(depth):
        wq, wk, wv = (torch.randn(d, d) / math.sqrt(d) for _ in range(3))
        h = F.layer_norm(x, (d,)) if pre_ln else x
        logits = (h @ wq) @ (h @ wk).T / math.sqrt(d)
        branch = torch.softmax(logits, dim=-1) @ h @ wv
        x = branch if branch_scale is None else x + branch_scale * branch
        log["erank"].append(effective_rank(x))
        log["centered"].append(effective_rank(x - x.mean(0)))
        # 仿 Dong 等 2021 §2.2 的 res(X) = X − 1xᵀ：这里除以 ‖X‖ 归一化，范数取 Frobenius、x 取行均值；FP32 下约 1e-7 即到底。
        log["residual"].append(((x - x.mean(0)).norm() / x.norm()).item())
        log["norm"].append(x.norm().item())
        log["max_logit"].append(logits.abs().max().item())
    return log


def nc_metrics(h, y, w, classes):
    """Papyan 等 2020 的末层几何：NC1 = tr(Σ_W Σ_B⁺)/C，类均值两两余弦与 −1/(C−1) 的偏差，自对偶距离。"""
    h, w = h.double(), w.double()
    means = torch.stack([h[y == c].mean(0) for c in range(classes)])
    m = means - h.mean(0)
    sigma_b = m.T @ m / classes
    dev = h - means[y]
    sigma_w = dev.T @ dev / len(h)
    # Σ_B 的秩至多 C−1：只在前 C−1 个特征方向上求伪逆，不依赖默认容差（float32 + 默认 rtol 会把零特征值当成非零）。
    lam, vec = torch.linalg.eigh(sigma_b)
    lam, vec = lam[-(classes - 1):], vec[:, -(classes - 1):]
    nc1 = torch.trace(sigma_w @ vec @ torch.diag(1 / lam) @ vec.T).item() / classes
    unit = F.normalize(m, dim=1)
    cos = (unit @ unit.T)[~torch.eye(classes, dtype=torch.bool)]
    etf = (cos + 1 / (classes - 1)).abs().mean().item()
    duality = (w / w.norm() - m / m.norm()).norm().square().item()
    return nc1, etf, duality


def train_to_collapse(weight_decay, steps=2000, classes=4, per_class=50, checkpoints=(0, 10, 100, 300, 2000)):
    """4 类高斯混合，MLP 16-128-128-32 加无偏置线性头，全批量 SGD；记录训练集与同分布新样本上的 NC 度量。"""
    torch.manual_seed(0)
    centers = torch.randn(classes, 16)
    y = torch.arange(classes).repeat_interleave(per_class)
    x, x_test = centers[y] + 1.5 * torch.randn(len(y), 16), centers[y] + 1.5 * torch.randn(len(y), 16)
    body = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 32), nn.ReLU())
    head = nn.Linear(32, classes, bias=False)
    params = list(body.parameters()) + list(head.parameters())
    opt = torch.optim.SGD(params, lr=0.05, momentum=0.9, weight_decay=weight_decay)
    log, first_perfect = {}, None
    for step in range(steps + 1):
        if step in checkpoints:
            with torch.no_grad():
                h, h_test = body(x), body(x_test)
                acc = (head(h).argmax(1) == y).float().mean().item()
                acc_test = (head(h_test).argmax(1) == y).float().mean().item()
                log[step] = (acc, acc_test, *nc_metrics(h, y, head.weight, classes),
                             nc_metrics(h_test, y, head.weight, classes)[0])
        if step == steps:
            break
        out = head(body(x))
        # 训练误差首次为零的一步：Papyan 等把训练精度到顶之后称为终末阶段（TPT）。
        if first_perfect is None and bool((out.argmax(1) == y).all()):
            first_perfect = step
        loss = F.cross_entropy(out, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return log, first_perfect, loss.item()


def dead_and_dormant(model, x, tau=0.1):
    """同时统计整批上 E|h|=0 的单元与 Sokar 等式 (1) 的 τ-dormant 比例。"""
    outputs, remove = capture(model, nn.ReLU)
    with torch.no_grad():
        model(x)
    remove()
    dead, dormant = [], []
    for h in outputs:
        mean_abs = h.abs().mean(0)
        # 整批上从未激活的单元记为 dead（τ=0 的极端情形）。
        dead.append((mean_abs == 0).float().mean().item())
        # Sokar 等 2023 式(1)：s_i = E|h_i| / 层内平均；整层死亡时分母为 0，全层记为 dormant，避免 NaN。
        layer_mean = mean_abs.mean()
        score = mean_abs / layer_mean if layer_mean > 0 else torch.zeros_like(mean_abs)
        dormant.append((score <= tau).float().mean().item())
    return dead, dormant


def destructive_step(lr):
    """三隐层 ReLU 分类网络做一步 SGD，然后在 2048 个探测样本上统计 dead 与 dormant。"""
    torch.manual_seed(6)
    model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                          nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
    probe = torch.randn(2048, 64)
    x, y = torch.randn(256, 64), torch.randint(10, (256,))
    # 一步学习率过大的 SGD：单步就把许多单元的预激活推到全负。
    F.cross_entropy(model(x), y).backward()
    with torch.no_grad():
        for p in model.parameters():
            p -= lr * p.grad
    return dead_and_dormant(model, probe)


def attention_entropy_sink(scale, key_bias=0.0, causal=True, T=128, d=64, heads=16):
    """16 个随机单头注意力：单位范数 token，‖W_K W_Qᵀ‖₂ = scale；key_bias 给首 token 的 logit 加 scale·key_bias。

    返回平均行熵、每行最大注意力的均值、Gu 等的 α₁（首 token 的平均注意力）和最大 |logit|。
    """
    g = torch.Generator().manual_seed(7)
    x = F.normalize(torch.randn(heads, T, d, generator=g, dtype=torch.float64), dim=-1)
    m = torch.randn(heads, d, d, generator=g, dtype=torch.float64)
    m = m / torch.linalg.matrix_norm(m, 2)[:, None, None]
    logits = scale * x @ m @ x.transpose(1, 2)
    logits[:, :, 0] += scale * key_bias
    max_logit = logits.abs().max().item()
    if causal:
        logits = logits.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
    a = torch.softmax(logits, dim=-1)
    entropy = -(a * a.clamp_min(1e-300).log()).sum(-1).mean().item()
    # Gu 等 2025 §3.2：α_k = (1/(T−k+1)) Σ_{i≥k} A_{i,k}；k=1 时就是首 token 那一列的平均。
    alpha1 = a[:, :, 0].mean(-1)
    return entropy, a.max(-1).values.mean().item(), alpha1, max_logit


def entropy_lower_bound(scale, T=128, d=64, heads=16):
    """Zhai 等 2023 定理 3.1：σ = ‖W_K W_Qᵀ‖₂‖XXᵀ‖₂，β = exp(−σ√(T/(T−1)))，取 16 个头里最小的界。"""
    g = torch.Generator().manual_seed(7)
    x = F.normalize(torch.randn(heads, T, d, generator=g, dtype=torch.float64), dim=-1)
    sigma = scale * torch.linalg.matrix_norm(x @ x.transpose(1, 2), 2)
    beta = torch.exp(-sigma * math.sqrt(T / (T - 1)))
    bound = torch.log(1 + (T - 1) * beta) + sigma * math.sqrt(T * (T - 1)) * beta / (1 + (T - 1) * beta)
    return bound.min().item()


def linear_cka(x, y):
    """Kornblith 等 2019 的线性 CKA：列中心化后 ‖YᵀX‖_F² / (‖XᵀX‖_F‖YᵀY‖_F)。"""
    x, y = x - x.mean(0), y - y.mean(0)
    return ((y.T @ x).norm() ** 2 / ((x.T @ x).norm() * (y.T @ y).norm())).item()


def hsic_unbiased(kx, ky):
    """Song 等 2012 的无偏 HSIC 估计（Nguyen 等 2021 式 (3) 的 HSIC_1），两个 Gram 矩阵的对角线先置零。"""
    n = kx.shape[0]
    kx, ky = kx.clone(), ky.clone()
    kx.fill_diagonal_(0)
    ky.fill_diagonal_(0)
    t = (kx * ky).sum() + kx.sum() * ky.sum() / ((n - 1) * (n - 2)) - 2 * (kx.sum(0) @ ky.sum(0)) / (n - 2)
    return (t / (n * (n - 3))).item()


def debiased_cka(x, y):
    """把线性 CKA 里的 HSIC 换成无偏估计。"""
    kx, ky = x @ x.T, y @ y.T
    return hsic_unbiased(kx, ky) / math.sqrt(hsic_unbiased(kx, kx) * hsic_unbiased(ky, ky))


def mean_cca(x, y):
    """CCA 相关系数的平均（SVCCA 第二步、不截断）：两组列中心化后 QR，典型相关 = svdvals(Q_xᵀ Q_y)。"""
    x, y = x - x.mean(0), y - y.mean(0)
    return torch.linalg.svdvals(torch.linalg.qr(x)[0].T @ torch.linalg.qr(y)[0]).mean().item()


def mutual_knn(x, y, k=10):
    """Huh 等 2024 的 m_NN：每个样本在两组表示里的 k 近邻集合交集大小 / k，再对样本取平均（欧氏距离）。"""
    def knn(z):
        dist = torch.cdist(z, z)
        dist.fill_diagonal_(float("inf"))
        return dist.topk(k, largest=False).indices
    a, b = knn(x), knn(y)
    return (a[:, :, None] == b[:, None, :]).any(-1).double().mean().item()


def mean_cosine(z):
    """全部不同样本对的平均余弦（Ethayarajh 的各向异性基线的全对版本），用 ‖Σu_i‖² 一次算完。"""
    unit = F.normalize(z, dim=1)
    n = len(unit)
    return ((unit.sum(0).square().sum() - n) / (n * (n - 1))).item()


def standardize(t):
    """逐维 z-score：每列减均值、除以标准差（Timkey & van Schijndel 对 rogue 维度的处置）。"""
    return (t - t.mean(0)) / t.std(0)


def outlier_pair(scale, n=1000, p=64, noise=0.3):
    """X = [S, a·o]；Y1 = [R, a·o] 只与 X 共享离群坐标 o；Y2 = S·Q + 噪声 与 X 共享 64 维主体、没有离群坐标。"""
    g = torch.Generator().manual_seed(8)
    s = torch.randn(n, p, generator=g, dtype=torch.float64)
    o = torch.randn(n, 1, generator=g, dtype=torch.float64)
    r = torch.randn(n, p, generator=g, dtype=torch.float64)
    q = torch.linalg.qr(torch.randn(p, p, generator=g, dtype=torch.float64))[0]
    y2 = s @ q + noise * torch.randn(n, p, generator=g, dtype=torch.float64)
    return torch.cat([s, scale * o], 1), torch.cat([r, scale * o], 1), y2


def report_rank_metrics():
    equal = with_spectrum([1.0] * 16)
    for f in (effective_rank, stable_rank, participation_ratio):
        assert abs(f(equal) - 16) < 1e-9
    # 一个大奇异值加 15 个 1：闭式解与测量值逐位比对。
    spiked = with_spectrum([10.0] + [1.0] * 15)
    p = torch.tensor([10.0] + [1.0] * 15, dtype=torch.float64) / 25
    exact = (math.exp(-(p * p.log()).sum().item()), 115 / 100, 115 ** 2 / (100 ** 2 + 15))
    measured = (effective_rank(spiked), stable_rank(spiked), participation_ratio(spiked))
    assert all(abs(m - e) < 1e-9 for m, e in zip(measured, exact))
    print(f"[秩指标] 16 个相等奇异值：三者都 = 16；σ=[10, 1×15]：erank {measured[0]:.3f}  "
          f"PR {measured[2]:.3f}  stable {measured[1]:.3f}")


def report_he_rank():
    outputs = he_layer_outputs()
    first, last = outputs[0], outputs[49]
    rms = last.square().mean().sqrt().item()
    # 同一个 He 网络：RMS 保住了，样本之间的差异却在深处塌掉；默认容差的数值秩看不出来。
    centered = last - last.mean(0)
    ranks = [effective_rank(z) for z in (first, last, first - first.mean(0), centered)]
    tail = (participation_ratio(centered), stable_rank(centered), int(torch.linalg.matrix_rank(centered)))
    assert ranks[1] < 0.1 * ranks[0] and ranks[3] < 0.25 * ranks[2] and tail[1] < 2 < 100 < tail[2]
    print(f"[He 网络的秩] 第50层 RMS {rms:.3f}；第1→50层 erank {ranks[0]:.1f} → {ranks[1]:.1f}，中心化后 "
          f"{ranks[2]:.1f} → {ranks[3]:.1f}；第50层中心化 PR {tail[0]:.2f}  stable {tail[1]:.2f}  "
          f"matrix_rank {tail[2]}/256")
    # matrix_rank 读到的是结构秩：第 49 层在全部样本上都 ≤0 的 ReLU 单元已死，
    # 第 50 层的输入（第 49 层 ReLU 输出）在 float64、极小容差下的精确秩就是上限。
    dead49 = int((outputs[48] <= 0).all(0).sum())
    relu49 = torch.relu(outputs[48])
    exact = int(torch.linalg.matrix_rank(relu49.double(), rtol=1e-9))
    # 精确秩比活单元数少多少：只在单个样本上为正的活单元，若落在同一个样本上，它们的列共线。
    active = (relu49 > 0).sum(0)
    live = int((active > 0).sum())
    single = (relu49[:, active == 1] > 0).double().argmax(0).tolist()
    shared = sum(single.count(i) for i in set(single) if single.count(i) > 1)
    collinear = len(single) - len(set(single))
    s = spectrum(centered)
    gap = (s[tail[2] - 1] / s[0]).item(), (s[tail[2]] / s[0]).item()
    assert live == 256 - dead49 and exact == live - collinear and tail[2] == exact and gap[0] > 100 * gap[1]
    # 随深度增加，ReLU 网络把不同输入映射得越来越平行：样本间平均余弦趋向 1。
    cosines = [mean_cosine(outputs[i]) for i in (0, 9, 24, 49)]
    assert cosines[-1] > 0.95
    print(f"[He 网络的秩] 第49层 {dead49}/256 个 ReLU 单元在 512 个样本上全为负，剩 {live} 个活单元，其中 {len(single)} 个只在"
          f"单个样本上为正、有 {shared} 个落在同一样本（列共线）；其 ReLU 输出的精确秩 {exact}")
    print(f"[He 网络的秩] 第50层中心化谱 "
          f"σ{tail[2]}/σ1 {gap[0]:.1e}，σ{tail[2] + 1}/σ1 {gap[1]:.1e}；第1/10/25/50层样本间平均余弦 "
          + " ".join(f"{c:.2f}" for c in cosines))


def report_intrinsic_dim():
    results, linear = {}, {}
    samples = manifold_samples()
    # 噪声尺度对照：无噪声弯曲流形上 N=2000 的最近邻距离中位数，与噪声向量的期望范数 0.3·√200 比。
    dist = torch.cdist(samples["弯曲 5 维"], samples["弯曲 5 维"])
    nn_median = dist.fill_diagonal_(float("inf")).min(1).values.median().item()
    print(f"[内在维数] 弯曲流形 N=2000 最近邻距离中位数 {nn_median:.2f}，噪声 0.3 的向量范数约 {0.3 * math.sqrt(200):.2f}")
    for name, x in samples.items():
        g = torch.Generator().manual_seed(10)
        # 抽稀检验（Facco 等）：N 从 2000 降到 125，估计值应大致不变；随 N 漂移说明噪声尺度在起作用。
        ids = [twonn(x[torch.randperm(len(x), generator=g)[:m]]) for m in (2000, 500, 125)]
        results[name], linear[name] = ids, pca_dim(x)
        print(f"[内在维数] {name:10s} 真值 5  TwoNN N=2000/500/125: " + " / ".join(f"{v:.1f}" for v in ids)
              + f"  PCA-90% 维数 {linear[name]}")
    (flat, curved, noisy), (_, curved_pca, _) = results.values(), linear.values()
    # 无噪声时 N=2000 的估计贴近真值、抽稀后在小样本涨落内；弯曲使 PCA 维数高估一个数量级。
    assert all(4.5 < v[0] < 5.5 and all(3.5 < u < 6.5 for u in v) for v in (flat, curved)) and curved_pca > 40
    assert noisy[0] > 2 * 5 and noisy[2] < 0.75 * noisy[0]
    # 高维时系统性低估：线性嵌入的 d 维高斯，N=2000。
    g = torch.Generator().manual_seed(11)
    high = {}
    for d in (10, 20, 40):
        z = torch.randn(2000, d, generator=g, dtype=torch.float64) @ torch.randn(d, 200, generator=g, dtype=torch.float64)
        high[d] = twonn(z)
    assert high[40] < 0.8 * 40 and high[10] > 0.85 * 10
    print("[内在维数] 线性嵌入的 d 维高斯 N=2000：" + "  ".join(f"d={d} → {v:.1f}" for d, v in high.items()))


def report_attention_collapse():
    result = {}
    for scale, pre_ln, name in [(None, False, "纯注意力"), (1.0, False, "残差 α=1"),
                                (1 / math.sqrt(48), False, "残差 α=1/√48"), (1.0, True, "Pre-LN α=1")]:
        log = attention_stack(scale, pre_ln)
        result[name] = log
        print(f"[秩坍缩] {name:10s} erank 第0/1/2/8/48层 "
              + " ".join(f"{log['erank'][i]:.1f}" for i in (0, 1, 2, 8, 48))
              + f"；第48层中心化 erank {log['centered'][48]:.1f}  相对残差 {log['residual'][48]:.2e}  "
              + f"‖X‖ {log['norm'][48]:.2e}  最大|logit| {log['max_logit'][48]:.2e}")
    # 第 0 层是随机输入本身：T=64 个样本下 erank 的有限样本参考值（不是上限，64×128 矩阵的 erank 最多 64），作对照。
    ceiling = result["纯注意力"]["erank"][0]
    blowup = result["残差 α=1"]
    below2 = next(i for i, r in enumerate(blowup["erank"]) if r < 2)
    print(f"[秩坍缩] 残差 α=1 的未中心化 erank 第 {below2} 层首次低于 2；‖X‖ 第0/8/16/48层 "
          + " ".join(f"{blowup['norm'][i]:.2g}" for i in (0, 8, 16, 48))
          + "；最大|logit| 第1/8/16/48层 " + " ".join(f"{blowup['max_logit'][i]:.2g}" for i in (1, 8, 16, 48)))
    assert result["纯注意力"]["erank"][2] < 2 and result["纯注意力"]["centered"][8] < 2
    # 无归一化的 α=1：未中心化秩塌到 1 是尺度爆炸造成的，中心化秩仍远高于 1；加 Pre-LN 后 logit 有界。
    assert blowup["erank"][48] < 2 and blowup["centered"][48] > 10 and blowup["max_logit"][48] > 1e6
    assert result["Pre-LN α=1"]["centered"][48] > 0.8 * ceiling and result["Pre-LN α=1"]["max_logit"][48] < 10
    assert result["残差 α=1/√48"]["erank"][48] > 0.95 * ceiling


def report_neural_collapse():
    runs = {}
    for wd in (5e-3, 0.0):
        log, first_perfect, loss = train_to_collapse(wd)
        runs[wd] = log
        print(f"[神经坍缩] wd={wd:g} 训练精度首次到 1.000 在第 {first_perfect} 步，第2000步 loss {loss:.2e}")
        for step, (acc, acc_test, nc1, etf, duality, nc1_test) in log.items():
            print(f"[神经坍缩]   第{step:4d}步 精度 训练/新样本 {acc:.3f}/{acc_test:.3f}  NC1 训练/新样本 "
                  f"{nc1:.3f}/{nc1_test:.3f}  |cos+1/3| {etf:.3f}  自对偶 {duality:.3f}")
    on, off = runs[5e-3], runs[0.0]
    # 训练误差到零之后（第 100 步起）NC1 继续下降；新样本上的 NC1 也在降但慢得多，与训练集的比值逐档拉大；
    # 没有权重衰减时几乎停住。
    assert on[100][0] == 1.0 and on[2000][2] < 0.5 * on[100][2] and on[2000][3] < 0.5 * on[100][3]
    ratios = [on[s][5] / on[s][2] for s in (100, 300, 2000)]
    assert on[2000][5] < on[300][5] < on[100][5] and ratios[0] < ratios[1] < ratios[2] and ratios[2] > 3
    assert off[2000][2] > 2 * on[2000][2]
    assert off[2000][2] > 0.85 * off[100][2]


def report_dead_units():
    results = {}
    for lr in (0.1, 100.0):
        dead, dormant = destructive_step(lr)
        results[lr] = dead, dormant
        print(f"[死单元] 一步 SGD lr={lr:<5g} 三个 ReLU 层 dead "
              + " ".join(f"{v:.3f}" for v in dead) + "；τ=0.1 dormant "
              + " ".join(f"{v:.3f}" for v in dormant))
    # 对照组没有死单元；大步之后最后一层的 dead 与 dormant 都明显高于对照。
    (ctrl_dead, ctrl_dormant), (dead, dormant) = results[0.1], results[100.0]
    assert max(ctrl_dead) == 0 and dead[-1] > 0.3 and dormant[-1] > 2 * ctrl_dormant[-1]


def report_attention_entropy():
    T = 128
    # 参考值：因果掩码下均匀注意力的平均行熵 (1/T)Σ ln i；logit 可交换时 E[α₁] = H_T/T（第 i 行落在首 token 的概率为 1/i）。
    uniform = sum(math.log(i) for i in range(1, T + 1)) / T
    exchangeable = sum(1 / i for i in range(1, T + 1)) / T
    print(f"[注意力熵] T={T}：全注意力最大熵 ln T = {math.log(T):.3f}，因果均匀熵 {uniform:.3f}，"
          f"可交换 logit 下 E[α₁] = H_T/T = {exchangeable:.4f}")
    rows = {}
    for bias in (0.0, 0.25):
        for scale in (0.5, 2, 8, 32, 128):
            ent, top, alpha1, max_logit = attention_entropy_sink(scale, bias)
            sink = (alpha1 > 0.3).double().mean().item()
            # 16 个头的均值有抽样涨落：标准误 = 逐头标准差 / √16。
            se = alpha1.std().item() / math.sqrt(len(alpha1))
            rows[bias, scale] = ent, alpha1.mean().item(), sink, se
            line = (f"[注意力熵] 首token偏置 {bias:<4g} ‖W_QK‖₂ {scale:<5g} 最大|logit| {max_logit:6.2f}  "
                    f"因果平均熵 {ent:.3f}（/均匀 {ent / uniform:.2f}）  行最大注意力 {top:.3f}  "
                    f"α₁ {alpha1.mean().item():.3f}（逐头标准差 {alpha1.std().item():.3f}，标准误 {se:.4f}）  Sink_0.3 {sink:.2f}")
            if bias == 0.0:
                full = attention_entropy_sink(scale, 0.0, causal=False)[0]
                bound = entropy_lower_bound(scale)
                assert full >= bound - 1e-9
                line += f"  全注意力熵 {full:.3f} 定理3.1下界 {bound:.3f}"
            print(line)
    # 无偏置：logit 放大时熵坍缩，但 α₁ 与可交换参考值的偏差在 3 个标准误以内、Sink 恒为 0；有偏置：同样的放大让 Sink 升到 1。
    assert rows[0.0, 128][0] < 0.2 * uniform and rows[0.0, 128][2] == 0
    z = [abs(rows[0.0, s][1] - exchangeable) / rows[0.0, s][3] for s in (0.5, 2, 8, 32, 128)]
    print(f"[注意力熵] 无偏置时 |α₁ − H_T/T| / 标准误，s=0.5…128：" + " ".join(f"{v:.1f}" for v in z))
    assert max(z) < 3
    assert rows[0.25, 8][2] == 0 and rows[0.25, 32][2] == 1 and rows[0.25, 32][0] < rows[0.0, 32][0]


def report_similarity():
    # [1] 不变性：正交变换加各向同性缩放下 CKA = 1；一般可逆线性变换下 CKA < 1，而平均 CCA 仍是 1。
    g = torch.Generator().manual_seed(12)
    x = torch.randn(1000, 64, generator=g, dtype=torch.float64)
    q = torch.linalg.qr(torch.randn(64, 64, generator=g, dtype=torch.float64))[0]
    a = torch.randn(64, 64, generator=g, dtype=torch.float64)
    inv = linear_cka(x, 3 * x @ q), linear_cka(x, x @ a), mean_cca(x, x @ a)
    assert abs(inv[0] - 1) < 1e-9 and inv[1] < 0.9 and abs(inv[2] - 1) < 1e-9
    print(f"[CKA 不变性] CKA(X, 3XQ) {inv[0]:.4f}  CKA(X, XA) {inv[1]:.4f}  平均 CCA(X, XA) {inv[2]:.4f}")
    # [2] 随机对照：独立随机矩阵，n 小 p 大时有偏 CKA 很高；CCA 在 p ≥ n−1 时恒为 1。
    controls = []
    for n, p in [(64, 2048), (2048, 64)]:
        xr = torch.randn(n, p, generator=g, dtype=torch.float64)
        yr = torch.randn(n, p, generator=g, dtype=torch.float64)
        controls.append((n, p, linear_cka(xr, yr), debiased_cka(xr, yr)))
    xr, yr = (torch.randn(100, 99, generator=g, dtype=torch.float64) for _ in range(2))
    cca_full = mean_cca(xr, yr)
    assert controls[0][2] > 0.9 and abs(controls[0][3]) < 0.05 and abs(cca_full - 1) < 1e-9
    print("[CKA 随机对照] " + "；".join(f"n={n} p={p} 有偏 {c:.3f} 去偏 {d:+.3f}" for n, p, c, d in controls)
          + f"；n=100 p=99 两组独立随机矩阵的平均 CCA {cca_full:.4f}")
    # [3] 离群维度：总体口径下 CKA(X,Y1) = a⁴/(64+a⁴)，CKA(X,Y2) = 8/((1+0.3²)√(64+a⁴))（本章推导）。
    flip = {}
    for scale in (1, 3, 10, 30):
        x, y1, y2 = outlier_pair(scale)
        pop1, pop2 = scale ** 4 / (64 + scale ** 4), 8 / (1.09 * math.sqrt(64 + scale ** 4))
        flip[scale] = (linear_cka(x, y1), linear_cka(x, y2), debiased_cka(x, y1), debiased_cka(x, y2),
                       mutual_knn(x, y1), mutual_knn(x, y2))
        c1, c2, d1, d2, m1, m2 = flip[scale]
        assert abs(d1 - pop1) < 0.03 and abs(d2 - pop2) < 0.03
        print(f"[CKA 离群维度] a={scale:<3d} CKA(X,Y1) {c1:.3f}（去偏 {d1:.3f}，总体 {pop1:.3f}）  "
              f"CKA(X,Y2) {c2:.3f}（去偏 {d2:.3f}，总体 {pop2:.3f}）  m_NN(X,Y1) {m1:.3f}  m_NN(X,Y2) {m2:.3f}")
    # 逐维标准化（Timkey & van Schijndel 的处置）后结论翻回来；去偏只修正有限样本偏差，修不了离群维度。
    x, y1, y2 = outlier_pair(30)
    sx, sy1, sy2 = standardize(x), standardize(y1), standardize(y2)
    fixed = linear_cka(sx, sy1), linear_cka(sx, sy2), mutual_knn(sx, sy1), mutual_knn(sx, sy2)
    print(f"[CKA 离群维度] a=30 逐维标准化后 CKA(X,Y1) {fixed[0]:.3f}  CKA(X,Y2) {fixed[1]:.3f}  "
          f"m_NN {fixed[2]:.3f} / {fixed[3]:.3f}（随机参考 k/(n−1) = {10 / 999:.3f}）")
    assert flip[1][1] > 0.9 > 0.1 > flip[1][0] and flip[10][0] > 0.9 > 0.1 > flip[10][1]
    assert flip[10][5] > flip[10][4] and flip[30][4] > flip[30][5] and fixed[1] > 0.9 > 0.1 > fixed[0]
    # [4] 同一个离群坐标若均值远离 0（rogue 维度），随机对平均余弦被推高；中心化后余弦回到 0，
    #     但方差 900 的坐标仍让中心化 erank 减半。
    rogue = torch.cat([x[:, :64], x[:, 64:] + 60], 1)
    cos = mean_cosine(rogue), mean_cosine(rogue - rogue.mean(0)), mean_cosine(standardize(rogue))
    ranks = effective_rank(x[:, :64] - x[:, :64].mean(0)), effective_rank(rogue - rogue.mean(0))
    assert cos[0] > 0.5 and abs(cos[1]) < 0.01 and abs(cos[2]) < 0.01 and ranks[1] < 0.6 * ranks[0]
    print(f"[各向异性] 离群坐标 30·o+60：随机对平均余弦 原始 {cos[0]:.3f}  中心化 {cos[1]:+.3f}  逐维标准化 "
          f"{cos[2]:+.3f}；中心化 erank 无离群坐标 {ranks[0]:.1f} → 有离群坐标 {ranks[1]:.1f}")


def main() -> None:
    report_rank_metrics()
    report_he_rank()
    report_intrinsic_dim()
    report_attention_collapse()
    report_neural_collapse()
    report_dead_units()
    report_attention_entropy()
    report_similarity()


if __name__ == "__main__":
    main()
