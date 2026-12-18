"""9.3 数值与信号诊断：非有限值定位、逐层方差、平均场相关映射、Jacobian 谱、残差与 LN 放置、μP 坐标检查，全部在 CPU 上核对。"""

import math
import re
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# 单线程使逐位结果在多次运行间一致。
torch.set_num_threads(1)


# ---------- 9.3.1 NaN 和 Inf 从哪一层开始 ----------

def first_nonfinite_module(model, x):
    """forward hook：记录第一个“输入有限、输出非有限”的模块名。"""
    found = []

    def make_hook(name):
        def hook(module, inputs, output):
            if not found and all(torch.isfinite(i).all() for i in inputs) and not torch.isfinite(output).all():
                found.append(name)
        return hook

    handles = [m.register_forward_hook(make_hook(n)) for n, m in model.named_modules() if n]
    model(x)
    for h in handles:
        h.remove()
    return found[0] if found else None


class NaiveSoftmax(nn.Module):
    """不减最大值的 softmax：fp16 下 exp(11.1) 已超过 65504。"""

    def forward(self, z):
        return z.exp() / z.exp().sum(-1, keepdim=True)


def where_sqrt(v):
    """陷阱：未选中的分支仍参与反向，sqrt 在 v≤0 处的梯度是 inf/nan，乘以 0 仍是 nan。"""
    return torch.where(v > 0, v.sqrt(), 0.0).sum()


def safe_where_sqrt(v):
    """修复：先用内层 where 把不安全的输入换成 1，再开方。"""
    return torch.where(v > 0, torch.where(v > 0, v, 1.0).sqrt(), 0.0).sum()


def anomaly_op_name(fn, x):
    """detect_anomaly 在反向产生 NaN 时抛 RuntimeError，从消息中取出 backward 节点名。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with torch.autograd.detect_anomaly():
            try:
                fn(x).backward()
            except RuntimeError as err:
                return re.search(r"Function '(\w+)' returned nan", str(err)).group(1)
    return None


# ---------- 9.3.2 逐层方差能否保持 ----------

def capture(model, kind):
    """给每个 kind 类型的子模块挂前向 hook，输出按调用顺序存进列表；返回列表与拆钩函数。"""
    outputs = []
    handles = [m.register_forward_hook(lambda m, i, o: outputs.append(o.detach()))
               for m in model.modules() if isinstance(m, kind)]
    return outputs, lambda: [h.remove() for h in handles]


def plain_mlp(depth, width, gain2, act=nn.ReLU, orthogonal=False):
    """无偏置的等宽 MLP：Var[w] = gain2 / fan_in（1 为 LeCun，2 为 He）；正交初始化把奇异值全部设为 √gain2。"""
    layers = []
    for _ in range(depth):
        linear = nn.Linear(width, width, bias=False)
        if orthogonal:
            nn.init.orthogonal_(linear.weight, gain=math.sqrt(gain2))
        else:
            nn.init.normal_(linear.weight, std=math.sqrt(gain2 / width))
        layers += [linear, act()]
    return nn.Sequential(*layers)


def activation_rms(gain2, depth=50, width=256):
    """hook 取每层预激活的 RMS，理论值按 He 等式 (7)(9) 每层乘 gain2/2 递推。"""
    torch.manual_seed(2)
    model = plain_mlp(depth, width, gain2)
    outputs, remove = capture(model, nn.Linear)
    with torch.no_grad():
        model(torch.randn(512, width))
    remove()
    rms = [o.square().mean().sqrt().item() for o in outputs]
    # 输入 N(0,1) 时 Var[y_1]=gain2，此后每层乘 ½·n·Var[w] = gain2/2。
    theory = [math.sqrt(gain2 * (gain2 / 2) ** l) for l in range(depth)]
    return rms, theory


def he_seed_spread(seeds=100, depth=50, width=256, batch=128):
    """同一个 He 递推换 100 组随机数：第 50 层 RMS 与理论值之比的分布，而不只是一个实例。"""
    ratios = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        w = torch.randn(depth, width, width) * math.sqrt(2.0 / width)
        x = torch.randn(batch, width)
        for l in range(depth):
            y = x @ w[l].T
            x = torch.relu(y)
        ratios.append(y.square().mean().sqrt().item() / math.sqrt(2.0))
    return torch.tensor(ratios)


# Gauss-Hermite 求积（概率学家权重 e^{-z²/2}）：101 个节点，权重归一化后 Σ w_k f(z_k) ≈ E_{z~N(0,1)} f(z)。
GH_Z, GH_W = np.polynomial.hermite_e.hermegauss(101)
GH_W = GH_W / GH_W.sum()
GH_Z1, GH_Z2 = np.meshgrid(GH_Z, GH_Z, indexing="ij")
GH_W2 = np.outer(GH_W, GH_W)


def tanh_prime(u):
    """tanh 的导数 1 − tanh²(u)。"""
    return 1.0 - np.tanh(u) ** 2


def length_fixed_point(sw2, sb2, iters=1000):
    """长度映射 q ← σw²·E[tanh²(√q z)] + σb²（Schoenholz 等式 3）迭代到不动点 q*。"""
    q = 1.0
    for _ in range(iters):
        q = sw2 * (GH_W * np.tanh(math.sqrt(q) * GH_Z) ** 2).sum() + sb2
    return q


def chi1(sw2, sb2):
    """χ1 = σw²·E[φ'(√q* z)²]（Schoenholz 式 5，Poole 式 7），返回 (χ1, q*)。"""
    q = length_fixed_point(sw2, sb2)
    return sw2 * (GH_W * tanh_prime(math.sqrt(q) * GH_Z) ** 2).sum(), q


def gaussian_pair_mean(f, c, q):
    """二维求积：u1=√q z1，u2=√q(c z1+√(1−c²) z2)，返回 E[f(u1) f(u2)]。"""
    u1 = math.sqrt(q) * GH_Z1
    u2 = math.sqrt(q) * (c * GH_Z1 + math.sqrt(max(1.0 - c * c, 0.0)) * GH_Z2)
    return (GH_W2 * f(u1) * f(u2)).sum()


def correlation_map(c, q, sw2, sb2):
    """相关映射（Schoenholz 式 4 除以 q*，Poole 式 6）：c_l = (σw²·E[φ(u1)φ(u2)] + σb²) / q*。"""
    return (sw2 * gaussian_pair_mean(np.tanh, c, q) + sb2) / q


def critical_sigma_w2(sb2, lo=1.0, hi=3.0):
    """二分求 χ1(σw², σb²) = 1 的 σw²：tanh 网络的有序–混沌边界。"""
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if chi1(mid, sb2)[0] < 1 else (lo, mid)
    return (lo + hi) / 2


def correlation_depth_scale(sw2, sb2):
    """返回 (χ1, q*, c*, ξ_c)：c* 由相关映射迭代得到，ξ_c⁻¹ = −log(σw²·E[φ'(u1*)φ'(u2*)])（Schoenholz 式 9）。"""
    ch, q = chi1(sw2, sb2)
    if ch < 1:
        # 有序相 c* = 1，式 9 化为 ξ_c⁻¹ = −log χ1。
        return ch, q, 1.0, -1.0 / math.log(ch)
    c = 0.6
    for _ in range(5000):
        c = correlation_map(c, q, sw2, sb2)
    slope = sw2 * gaussian_pair_mean(tanh_prime, c, q)
    return ch, q, c, -1.0 / math.log(slope)


def simulate_correlations(configs, sb2, c0=0.6, depth=60, width=1000, pairs=32):
    """宽 1000 的随机 tanh 网络：32 对相关系数为 c0 的输入从 q* 出发，逐层记录每对（未中心化）余弦的平均。
    各配置共用同一组标准正态随机数，只按 √σw² 缩放，差别只来自 σw²。"""
    g = torch.Generator().manual_seed(7)
    a = torch.randn(pairs, width, generator=g, dtype=torch.float64)
    b = c0 * a + math.sqrt(1 - c0 ** 2) * torch.randn(pairs, width, generator=g, dtype=torch.float64)
    hs = {sw2: torch.cat([a, b]) * math.sqrt(q) for sw2, q in configs}
    curves = {sw2: [c0] for sw2, _ in configs}
    for _ in range(depth):
        w = torch.randn(width, width, generator=g, dtype=torch.float64) / math.sqrt(width)
        bias = torch.randn(width, generator=g, dtype=torch.float64) * math.sqrt(sb2)
        for sw2, _ in configs:
            h = torch.tanh(hs[sw2]) @ (math.sqrt(sw2) * w).T + bias
            hs[sw2] = h
            ha, hb = h[:pairs], h[pairs:]
            curves[sw2].append(((ha * hb).sum(1) / (ha.norm(dim=1) * hb.norm(dim=1))).mean().item())
    return curves


# ---------- 9.3.3 梯度能否原样传回 ----------

def jacobian_singular_values(gain2, orthogonal, depth=32, width=256):
    """在 RMS 0.1 的输入处用 autograd 求 tanh 网络完整的输入-输出 Jacobian（float64），再取奇异值。"""
    torch.manual_seed(3)
    model = plain_mlp(depth, width, gain2, act=nn.Tanh, orthogonal=orthogonal).double()
    # 输入 RMS 取 0.1（q⁰=0.01）：tanh 工作在近线性区，σw²=1 才是临界点（χ1=1）。
    x = 0.1 * torch.randn(width, dtype=torch.float64)
    # J = ∏ D_l W_l（Pennington 等 2017 式 2）。
    jac = torch.autograd.functional.jacobian(model, x)
    return torch.linalg.svdvals(jac)


# ---------- 9.3.4 残差和归一化怎样改变尺度 ----------

def residual_stack(depth, mode, seed, alpha=1.0, d=64, n=16, batch=8, vocab=128):
    """Xiong 等 2020 §3.3 的简化 Transformer：单头，W_Q=W_K=0（注意力为均匀平均），W_V、W_1、W_2 取 N(0, 1/d)，
    无偏置，输入 N(0, I)。mode 为 "post"、"pre" 或 "none"（无归一化，分支乘 alpha）。
    返回逐层 ‖∂L/∂W_2‖_F、每块输出的 E‖x‖²/d（float64 统计）、Post-LN 第二个 LN 之前的 E‖x^{post,5}‖²/d。"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, n, d, generator=g)
    y = torch.randint(vocab, (batch, n), generator=g)
    emb = torch.randn(vocab, d, generator=g) / math.sqrt(d)
    w2s, stream, before_ln = [], [], []

    def sq(t):
        return t.double().square().sum(-1).mean().item() / d

    for _ in range(depth):
        wv, w1 = (torch.randn(d, d, generator=g) / math.sqrt(d) for _ in range(2))
        w2 = (torch.randn(d, d, generator=g) / math.sqrt(d)).requires_grad_(mode != "none")
        w2s.append(w2)

        def attn(h):
            return h.mean(1, keepdim=True).expand_as(h) @ wv

        def ffn(h):
            return torch.relu(h @ w1) @ w2

        if mode == "post":
            x3 = F.layer_norm(x + attn(x), (d,))
            x5 = x3 + ffn(x3)
            before_ln.append(sq(x5))
            x = F.layer_norm(x5, (d,))
        elif mode == "pre":
            x3 = x + attn(F.layer_norm(x, (d,)))
            x = x3 + ffn(F.layer_norm(x3, (d,)))
        else:
            x3 = x + alpha * attn(x)
            x = x3 + alpha * ffn(x3)
        stream.append(sq(x))
    if mode == "none":
        return None, stream, before_ln
    # Pre-LN 在输出前另有一个最终 LN（Xiong 等表 1）；损失为对随机标签的交叉熵。
    out = F.layer_norm(x, (d,)) if mode == "pre" else x
    F.cross_entropy((out @ emb.T).reshape(-1, vocab), y.reshape(-1)).backward()
    return [w.grad.norm().item() for w in w2s], stream, before_ln


def seed_mean(depth, mode, seeds=16, **kw):
    """对 16 个种子取平均：返回逐层梯度范数、逐层 E‖x‖²/d、E‖x^{post,5}‖²/d 的均值。"""
    runs = [residual_stack(depth, mode, s, **kw) for s in range(seeds)]
    mean = lambda k: torch.tensor([r[k] for r in runs], dtype=torch.float64).mean(0)
    return (mean(0) if mode != "none" else None), mean(1), (mean(2) if mode == "post" else None)


# ---------- 9.3.5 放大宽度和深度后尺度是否不变 ----------

def coord_check(width, mup, lr=1e-2, base=64):
    """32→n→n→10 的 MLP，无偏置；同一批数据、同一 lr，只走 1 步 Adam，记录隐藏预激活与 logits 变化量的坐标 RMS。"""
    torch.manual_seed(0)
    x, y = torch.randn(64, 32), torch.randint(0, 10, (64,))
    torch.manual_seed(1)
    w1, w2, w3 = (nn.Linear(a, b, bias=False) for a, b in [(32, width), (width, width), (width, 10)])
    # SP 沿用 nn.Linear 默认初始化 U(±1/√fan_in)（方差 1/(3·fan_in)），三层同一学习率。
    groups = [{"params": [w1.weight, w2.weight, w3.weight], "lr": lr}]
    if mup:
        # TP V 表 3（Adam）：输入、隐藏层方差 1/fan_in；输出方差 ∝ 1/fan_in²，以 base 宽度标定。
        # 这里用高斯初始化，标准差比 SP 的均匀分布大 √3，所以宽度 64 处两组并不重合，比较的是斜率。
        nn.init.normal_(w1.weight, std=32 ** -0.5)
        nn.init.normal_(w2.weight, std=width ** -0.5)
        nn.init.normal_(w3.weight, std=base ** 0.5 / width)
        # 输入层 LR 不变；隐藏层和输出层 LR ∝ 1/fan_in，按 base/width 相对缩放。
        groups = [{"params": [w1.weight], "lr": lr}, {"params": [w2.weight, w3.weight], "lr": lr * base / width}]
    opt = torch.optim.Adam(groups)

    def forward():
        h2 = w2(torch.relu(w1(x)))
        return h2, w3(torch.relu(h2))

    with torch.no_grad():
        h_0, z_0 = forward()
    opt.zero_grad()
    F.cross_entropy(forward()[1], y).backward()
    opt.step()
    with torch.no_grad():
        h_1, z_1 = forward()
    # Adam 第一步的更新是 lr·sign(g)。
    return (h_1 - h_0).pow(2).mean().sqrt().item(), (z_1 - z_0).pow(2).mean().sqrt().item()


def loglog_slope(widths, values):
    """log(values) 对 log(widths) 的最小二乘斜率。"""
    return float(np.polyfit(np.log(widths), np.log(values), 1)[0])


# ---------- 报告 ----------

def report_nonfinite():
    """9.3.1：前向用 hook 找首个非有限模块，反向用 detect_anomaly 找 NaN 节点，并演示双重 where。"""
    # 前向非有限：fp16 下朴素 softmax 溢出为 inf/inf；同一组线性层换成 nn.Softmax 作对照。
    torch.manual_seed(0)
    naive = nn.Sequential(nn.Linear(8, 16), NaiveSoftmax(), nn.Linear(16, 4)).half()
    stable = nn.Sequential(naive[0], nn.Softmax(-1), naive[2])
    x = 20 * torch.randn(4, 8, dtype=torch.float16)
    culprit = first_nonfinite_module(naive, x)
    assert culprit == "1" and first_nonfinite_module(stable, x) is None and torch.isfinite(stable(x)).all()
    print(f"[前向非有限] fp16：首个输出非有限的模块是 {culprit}（{type(naive[1]).__name__}），换成 nn.Softmax 后全部有限")
    # 反向 NaN：前向值正常，梯度在 v≤0 的两个坐标上变成 nan。
    point = torch.tensor([-1.0, 0.0, 4.0], requires_grad=True)
    where_sqrt(point).backward()
    trap_grad = point.grad.clone()
    point.grad = None
    safe_where_sqrt(point).backward()
    op = anomaly_op_name(where_sqrt, point.detach().requires_grad_())
    assert torch.isnan(trap_grad[:2]).all() and point.grad.tolist() == [0.0, 0.0, 0.25] and op == "SqrtBackward0"
    print(f"[where 陷阱] 前向 {where_sqrt(point).item():.1f}，梯度 {trap_grad.tolist()}；"
          f"detect_anomaly 指向 {op}；双重 where 后梯度 {point.grad.tolist()}")


def report_variance():
    """9.3.2：三种初始化的逐层 RMS 对照 He 递推，再用 100 个种子看有限宽度涨落。"""
    for gain2, name in [(1.0, "1/fan_in"), (2.0, "2/fan_in (He)"), (3.0, "3/fan_in")]:
        rms, theory = activation_rms(gain2)
        # 有限宽度下逐层涨落会累积；2 倍带只对这个种子（seed 2）成立，换种子见 he_seed_spread。
        assert all(0.5 < r / t < 2.0 for r, t in zip(rms, theory))
        print(f"[方差传播] Var[w]={name:14s} 第1/10/25/50层 RMS "
              + " ".join(f"{rms[i]:.3g}" for i in (0, 9, 24, 49))
              + f"；理论第50层 {theory[49]:.3g}；实测/理论 第10/25/50层 "
              + " ".join(f"{rms[i] / theory[i]:.2f}" for i in (9, 24, 49)))
    spread = he_seed_spread()
    log_std = spread.log().std().item()
    outside = ((spread < 0.5) | (spread > 2)).float().mean().item()
    # 单层因子 ‖x_{l+1}‖²/‖x_l‖² 均值 1、方差约 5/n：log RMS 的均值约 −5L/(4n)、标准差约 √(5L/n)/2（L=49）。
    predicted, median = math.sqrt(5 * 49 / 256) / 2, math.exp(-5 * 49 / (4 * 256))
    assert 0.6 < log_std / predicted < 1.4 and spread.median() < 1
    print(f"[He 种子分布] 100 个种子第50层 RMS/理论：中位数 {spread.median().item():.2f}（估算 {median:.2f}），"
          f"(RMS/理论)² 均值 {spread.square().mean().item():.2f}，log 标准差 {log_std:.2f}（估算 {predicted:.2f}），"
          f"范围 {spread.min().item():.2f}–{spread.max().item():.2f}，落在 2 倍带外 {outside:.0%}")


def report_mean_field():
    """9.3.2：tanh 网络的 χ1、q*、c*、ξ_c，与宽 1000 随机网络逐层相关系数对照。"""
    sb2 = 0.05
    crit = critical_sigma_w2(sb2)
    assert abs(chi1(crit, sb2)[0] - 1) < 1e-9
    print(f"[平均场] tanh，σb²={sb2}：χ1=1 的临界 σw² = {crit:.4f}")
    grid = [1.0, 1.5, crit, 2.5]
    theory = {sw2: correlation_depth_scale(sw2, sb2) for sw2 in grid}
    curves = simulate_correlations([(sw2, theory[sw2][1]) for sw2 in grid], sb2)
    layers = np.arange(10, 61)
    for sw2 in grid:
        ch, q, c_star, xi = theory[sw2]
        # 同一个 q*、同一个 c0，把相关映射迭代 60 次，与模拟逐层对照。
        mapped = [0.6]
        for _ in range(60):
            mapped.append(correlation_map(mapped[-1], q, sw2, sb2))
        sim = curves[sw2]
        gap = max(abs(a - b) for a, b in zip(mapped, sim))
        assert gap < 0.06
        label = "临界" if sw2 == crit else ("有序" if ch < 1 else "混沌")
        line = (f"[平均场] σw²={sw2:.4f}（{label}）χ1 {ch:.4f}  q* {q:.4f}  c* {c_star:.4f}  "
                f"c 第10/30/60层 映射 {mapped[10]:.4f} {mapped[30]:.4f} {mapped[60]:.4f}  "
                f"模拟 {sim[10]:.4f} {sim[30]:.4f} {sim[60]:.4f}  逐层最大偏差 {gap:.3f}")
        if sw2 == crit:
            # 临界点 ξ_c 发散：1−c 只按幂律缓慢减小，60 层后仍远离 1。
            assert 1 - sim[60] > 0.05 and abs(sim[60] - mapped[60]) < 0.01
            line += f"；1−c 第60层 映射 {1 - mapped[60]:.4f} 模拟 {1 - sim[60]:.4f}"
        elif ch < 1:
            # 有序相：1−c_l ≈ (1−c_{l−1})·χ1，对第 10–60 层的 log(1−c) 拟合斜率，得到实测衰减长度。
            fitted = -1.0 / np.polyfit(layers, np.log(1 - np.array(sim[10:])), 1)[0]
            assert abs(fitted / xi - 1) < 0.05
            line += f"；ξ_c={xi:.2f}（6ξ_c={6 * xi:.1f}），模拟拟合衰减长度 {fitted:.2f}"
        else:
            # 混沌相：c 收敛到 c*<1，有限宽度的涨落在 c* 附近不再衰减。
            assert c_star < 0.5 and abs(sim[60] - c_star) < 0.05
            line += f"；ξ_c={xi:.2f}（6ξ_c={6 * xi:.1f}），第60层 模拟−c* {sim[60] - c_star:+.4f}"
        print(line)
        # 作图用：每 5 层一个点。
        print(f"[平均场曲线] σw²={sw2:.4f} 第0,5,…,60层 c：映射 " + " ".join(f"{mapped[i]:.4f}" for i in range(0, 61, 5))
              + "；模拟 " + " ".join(f"{sim[i]:.4f}" for i in range(0, 61, 5)))


def report_jacobian():
    """9.3.3：四种配置下 32 层 tanh 网络输入-输出 Jacobian 的奇异值。"""
    stats = {}
    for gain2, orthogonal, name in [(0.5, False, "高斯 σw²=0.5"), (1.0, False, "高斯 σw²=1"),
                                    (1.0, True, "正交 σw²=1"), (4.0, False, "高斯 σw²=4")]:
        s = jacobian_singular_values(gain2, orthogonal)
        # s<1e-3 的方向在 32 层后基本丢失：平均增益 mean(s²) 看不出这一点。
        stats[name] = (s.square().mean().item(), s.min().item(), s.max().item(), (s < 1e-3).double().mean().item())
        # 32 层后大量奇异值远小于 1e-3（多数已低于 float64 底噪 ~1e-15·s_max），统一只记为 <1e-3。
        low = f"{stats[name][1]:.2f}" if stats[name][1] >= 1e-3 else "<1e-3"
        print(f"[Jacobian] tanh 32 层 {name:11s} mean(s²) {stats[name][0]:.3g}  s_min {low}  "
              f"s_max {stats[name][2]:.3g}  s<1e-3 的比例 {stats[name][3]:.2f}")
    assert stats["高斯 σw²=0.5"][2] < 1e-3 and stats["高斯 σw²=4"][2] > 1e3
    assert stats["正交 σw²=1"][1] > 0.4 and stats["正交 σw²=1"][2] < 1
    assert stats["高斯 σw²=1"][2] > 5 and stats["高斯 σw²=1"][3] > 0.5


def report_residual():
    """9.3.4：无归一化残差的分支缩放，以及 Post-LN 与 Pre-LN 在初始化时的残差流尺度和逐层梯度。"""
    # 无归一化残差：每块 E‖x‖² 乘 (1+α²a)(1+α²/2)，a∈[0,1] 是注意力分支的相对贡献，故有上下界。
    for depth in (16, 64, 256):
        cells = []
        for alpha, name in [(1.0, "α=1"), (depth ** -0.5, "α=1/√L")]:
            _, stream, _ = seed_mean(depth, "none", seeds=4, alpha=alpha)
            low, high = (1 + alpha ** 2 / 2) ** depth, ((1 + alpha ** 2) * (1 + alpha ** 2 / 2)) ** depth
            last = stream[-1].item()
            if math.isfinite(last):
                assert low <= last <= high
                cells.append(f"{name} {last:.3g}（界 {low:.3g}–{high:.3g}）")
            else:
                # 只允许未缩放的分支溢出：fp32 最大有限值约 3.4e38，残差流本身变成 inf。
                assert alpha == 1.0 and depth == 256
                first_bad = int(torch.nonzero(~torch.isfinite(stream))[0]) + 1
                cells.append(f"{name} 非有限，首次出现在第 {first_bad} 块")
        print(f"[残差缩放] 无归一化 L={depth:3d} E‖x_L‖²/d：" + "；".join(cells))

    last_grad = {}
    for depth in (6, 12, 24, 48):
        post_g, post_x, post5 = seed_mean(depth, "post")
        pre_g, pre_x, _ = seed_mean(depth, "pre")
        last_grad[depth] = post_g[-1].item(), pre_g[-1].item(), pre_x[-1].item()
        # 引理 2：Post-LN 第二个 LN 之前 E‖x^{post,5}‖² = 3d/2；Pre-LN 经过 l 块后在 (1+l/2)d 与 (1+3l/2)d 之间。
        assert abs(post5.mean().item() - 1.5) < 0.05
        assert all(1 + l / 2 <= v <= 1 + 3 * l / 2 for l, v in enumerate(pre_x.tolist(), start=1))
        # 逐层分布：Pre-LN 靠近输入的层梯度更大，且随 L 加剧；Post-LN 末层只略高于首层（逐层不单调），只断言方向。
        assert pre_g[-1] < 0.5 * pre_g[0] and post_g[-1] > post_g[0]
        if depth == 24:
            # 作图用：L=24 的逐层梯度范数。
            print("[LN 放置曲线] L=24 逐层 ‖∂L/∂W2‖ Post-LN " + " ".join(f"{v:.3f}" for v in post_g.tolist())
                  + "；Pre-LN " + " ".join(f"{v:.3f}" for v in pre_g.tolist()))
            print("[LN 放置曲线] L=24 Pre-LN 第1,…,24块后 E‖x‖²/d " + " ".join(f"{v:.2f}" for v in pre_x.tolist()))
        print(f"[LN 放置] L={depth:2d} ‖∂L/∂W2‖ 首/中/末层 Post-LN {post_g[0]:.3f} {post_g[depth // 2]:.3f} "
              f"{post_g[-1]:.3f}（末/首 {post_g[-1] / post_g[0]:.2f}）  Pre-LN {pre_g[0]:.3f} {pre_g[depth // 2]:.3f} "
              f"{pre_g[-1]:.3f}（末/首 {pre_g[-1] / pre_g[0]:.2f}）；E‖x^post,5‖²/d {post5.mean().item():.3f}；"
              f"Pre-LN E‖x_L‖²/d {pre_x[-1].item():.2f}（引理 2 界 {1 + depth / 2:.0f}–{1 + 3 * depth / 2:.0f}）")
    depths = list(last_grad)
    post_last = [last_grad[L][0] for L in depths]
    pre_last = [last_grad[L][1] for L in depths]
    slope_post, slope_pre = loglog_slope(depths, post_last), loglog_slope(depths, pre_last)
    # 定理 1：Post-LN 末层梯度与 L 无关；Pre-LN 被最终 LN 的 Jacobian（∝ √d/‖x‖，引理 3）压低。
    predicted = math.sqrt(last_grad[6][2] / last_grad[48][2])
    measured = pre_last[-1] / pre_last[0]
    assert abs(slope_post) < 0.15 and -0.6 < slope_pre < -0.4 and abs(measured / predicted - 1) < 0.25
    print(f"[LN 放置] 末层 ‖∂L/∂W2‖ 对 L=6/12/24/48 的双对数斜率：Post-LN {slope_post:+.2f}，Pre-LN {slope_pre:+.2f}；"
          f"Pre-LN L=48 与 L=6 之比 {measured:.3f}，按 √(E‖x_6‖²/E‖x_48‖²) 预测 {predicted:.3f}")


def report_coord_check():
    """9.3.5：SP 与 μP 在 5 个宽度上走一步 Adam 后的坐标变化量及其宽度斜率。"""
    # SP 的隐藏层更新斜率约 1、logits 约 1.5；μP 两者都平。
    widths = [64, 128, 256, 512, 1024]
    for mup in (False, True):
        dh, dz = zip(*(coord_check(w, mup) for w in widths))
        s_h, s_z = loglog_slope(widths, dh), loglog_slope(widths, dz)
        if mup:
            assert abs(s_h) < 0.1 and abs(s_z) < 0.1
        else:
            assert 0.85 < s_h < 1.1 and 1.3 < s_z < 1.7
        name = "μP" if mup else "SP"
        print(f"[坐标检查] {name} 1 步 Adam 后 RMS(Δh)：", " ".join(f"{v:.3f}" for v in dh), f"斜率 {s_h:+.2f}；",
              "RMS(Δlogits)：", " ".join(f"{v:.3f}" for v in dz), f"斜率 {s_z:+.2f}")


def main() -> None:
    """按章节顺序运行全部报告。"""
    report_nonfinite()
    report_variance()
    report_mean_field()
    report_jacobian()
    report_residual()
    report_coord_check()


if __name__ == "__main__":
    main()
