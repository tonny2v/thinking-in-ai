"""训练前与初始化时的诊断：初始损失、反传依赖、信号传播、表示秩与死单元，全部在 CPU 上核对。"""

import math

import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)


def capture(model, kind):
    # 给每个 kind 类型的子模块挂前向 hook，输出按调用顺序存进列表；返回列表与拆钩函数。
    outputs = []
    handles = [m.register_forward_hook(lambda m, i, o: outputs.append(o.detach()))
               for m in model.modules() if isinstance(m, kind)]
    return outputs, lambda: [h.remove() for h in handles]


def initial_loss(classes=64, embedding_scale=False):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(32, 256), nn.ReLU(), nn.Linear(256, classes))
    # 常见错误：读出层沿用 nn.Embedding 的默认 N(0,1)（如未缩放的权重共享），没有 1/√fan_in。
    if embedding_scale:
        nn.init.normal_(model[2].weight, std=1.0)
    x, y = torch.randn(4096, 32), torch.randint(classes, (4096,))
    with torch.no_grad():
        logits = model(x)
    return F.cross_entropy(logits, y).item(), logits.std().item()


def causal_attention(x, mask_shift=0, view_bug=False):
    # x 按 (T, B, d) 时间优先排列，注意力要 (B, T, d)；view 只改形状不搬数据，会把样本和时间搅在一起。
    T, B, d = x.shape
    h = x.view(B, T, d) if view_bug else x.transpose(0, 1)
    # mask_shift=1 模拟错一位的因果掩码：位置 t 能看到 t+1。
    mask = torch.ones(T, T, dtype=torch.bool).tril(diagonal=mask_shift)
    return F.scaled_dot_product_attention(h, h, h, attn_mask=mask)


def dependency(forward, b, t, T=8, B=4, d=16):
    torch.manual_seed(1)
    x = torch.randn(T, B, d, requires_grad=True)
    # 平凡损失：只取样本 b、位置 t 的输出求和，反传后看梯度落在哪些输入上。
    forward(x)[b, t].sum().backward()
    touched = x.grad.abs().sum(-1) > 0
    positions = touched[:, b].nonzero().flatten().tolist()
    samples = touched.any(0).nonzero().flatten().tolist()
    return positions, samples


def plain_mlp(depth, width, gain2, act=nn.ReLU, orthogonal=False):
    layers = []
    for _ in range(depth):
        linear = nn.Linear(width, width, bias=False)
        # Var[w] = gain2 / fan_in：gain2=1 为 LeCun，2 为 He；正交初始化把奇异值全部设为 √gain2。
        if orthogonal:
            nn.init.orthogonal_(linear.weight, gain=math.sqrt(gain2))
        else:
            nn.init.normal_(linear.weight, std=math.sqrt(gain2 / width))
        layers += [linear, act()]
    return nn.Sequential(*layers)


def activation_rms(gain2, depth=50, width=256):
    torch.manual_seed(2)
    model = plain_mlp(depth, width, gain2)
    outputs, remove = capture(model, nn.Linear)
    with torch.no_grad():
        model(torch.randn(512, width))
    remove()
    rms = [o.square().mean().sqrt().item() for o in outputs]
    # He 等 2015 式(7)(9)：输入 N(0,1) 时 Var[y_1]=gain2，此后每层乘 ½·n·Var[w] = gain2/2。
    theory = [math.sqrt(gain2 * (gain2 / 2) ** l) for l in range(depth)]
    return rms, theory, outputs


def he_seed_spread(seeds=100, depth=50, width=256, batch=128):
    # 同一个 He 递推换 100 组随机数：第 50 层 RMS 与理论值之比的分布，而不只是一个实例。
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


def jacobian_singular_values(gain2, orthogonal, depth=32, width=256):
    torch.manual_seed(3)
    model = plain_mlp(depth, width, gain2, act=nn.Tanh, orthogonal=orthogonal).double()
    # 输入 RMS 取 0.1（q⁰=0.01）：tanh 工作在近线性区，σw²=1 才是临界点（χ1=1）。
    x = 0.1 * torch.randn(width, dtype=torch.float64)
    # 输入-输出 Jacobian J = ∏ D_l W_l（Pennington 等 2017 式(2)），用 autograd 一次求出。
    jac = torch.autograd.functional.jacobian(model, x)
    return torch.linalg.svdvals(jac)


def spectrum(z):
    return torch.linalg.svdvals(z.double())


def effective_rank(z):
    # Roy & Vetterli 2007 定义 1：p_k = σ_k / Σσ，erank = exp(H(p))；RankMe 同此口径，σ 不平方。
    p = spectrum(z)
    p = p / p.sum()
    return torch.exp(-(p * p.clamp_min(1e-300).log()).sum()).item()


def stable_rank(z):
    # ‖Z‖_F² / ‖Z‖_2²（Rudelson & Vershynin），即 σ² 分布的 exp(H_∞)。
    s = spectrum(z)
    return (s.square().sum() / s[0] ** 2).item()


def participation_ratio(z):
    # (Σλ)² / Σλ²，λ = σ²；对列中心化后的 Z 就是协方差特征值，即 σ² 分布的 exp(H_2)。
    lam = spectrum(z).square()
    return (lam.sum() ** 2 / lam.square().sum()).item()


def with_spectrum(singular_values, n=64):
    # 用两个随机正交矩阵夹住给定奇异值，造出谱已知的 n×n 矩阵。
    torch.manual_seed(4)
    u = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))[0]
    v = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))[0]
    s = torch.zeros(n, dtype=torch.float64)
    s[:len(singular_values)] = torch.tensor(singular_values, dtype=torch.float64)
    return u @ torch.diag(s) @ v.T


def attention_stack(branch_scale, pre_ln=False, depth=48, T=64, d=128):
    # branch_scale=None 为纯注意力（无残差）；否则 x ← x + branch_scale·Attn(h)，h 为 x 或 LayerNorm(x)。
    # 没有 MLP；pre_ln=False 时也没有任何归一化，‖X‖ 与注意力 logit 可以无界增长。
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
        # Dong 等 2021 的相对残差 ‖X − 1xᵀ‖/‖X‖（此处用 Frobenius 范数、x 取行均值）；FP32 下约 1e-7 即到底。
        log["residual"].append(((x - x.mean(0)).norm() / x.norm()).item())
        log["norm"].append(x.norm().item())
        log["max_logit"].append(logits.abs().max().item())
    return log


def dead_and_dormant(model, x, tau=0.1):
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


def report_initial_loss():
    ln_c = math.log(64)
    loss, std = initial_loss()
    bad_loss, bad_std = initial_loss(embedding_scale=True)
    assert abs(loss - ln_c) < 0.05 and bad_loss > 2 * ln_c
    print(f"[初始损失] ln 64 = {ln_c:.4f}；默认初始化 {loss:.4f}（logit std {std:.3f}）；"
          f"读出层 N(0,1) {bad_loss:.2f}（logit std {bad_std:.2f}）")


def report_dependency():
    # 首、中、尾每个位置都测：输出 t 只能依赖输入 ≤t，且只能依赖本样本。
    for t in range(8):
        assert dependency(causal_attention, b=1, t=t) == (list(range(t + 1)), [1])
    shifted, _ = dependency(lambda x: causal_attention(x, mask_shift=1), b=1, t=3)
    _, mixed = dependency(lambda x: causal_attention(x, view_bug=True), b=1, t=3)
    assert shifted == list(range(5)) and mixed == [0, 1, 2, 3]
    print(f"[反传依赖] 正确掩码：t=0..7 都只依赖 ≤t 且只依赖本样本；"
          f"错一位掩码 t=3 依赖位置 {shifted}；view 代替 transpose 时样本 1 依赖样本 {mixed}")


def report_signal():
    for gain2, name in [(1.0, "1/fan_in"), (2.0, "2/fan_in (He)"), (3.0, "3/fan_in")]:
        rms, theory, outputs = activation_rms(gain2)
        # 有限宽度下逐层涨落会累积；2 倍带只对这个种子（seed 2）成立，换种子见 he_seed_spread。
        assert all(0.5 < r / t < 2.0 for r, t in zip(rms, theory))
        print(f"[方差传播] Var[w]={name:14s} 第1/10/25/50层 RMS "
              + " ".join(f"{rms[i]:.3g}" for i in (0, 9, 24, 49))
              + f"；理论第50层 {theory[49]:.3g}")
        if gain2 == 2.0:
            first, last = outputs[0], outputs[49]
    # 同一个 He 网络：RMS 保住了，样本之间的差异却在深处塌掉；默认容差的数值秩看不出来。
    centered = last - last.mean(0)
    ranks = [effective_rank(z) for z in (first, last, first - first.mean(0), centered)]
    tail = (participation_ratio(centered), stable_rank(centered), int(torch.linalg.matrix_rank(centered)))
    assert ranks[1] < 0.1 * ranks[0] and ranks[3] < 0.25 * ranks[2] and tail[1] < 2 < 100 < tail[2]
    print(f"[He 网络的秩] 第1→50层 erank {ranks[0]:.1f} → {ranks[1]:.1f}，中心化后 {ranks[2]:.1f} → "
          f"{ranks[3]:.1f}；第50层中心化 PR {tail[0]:.2f}  stable {tail[1]:.2f}  matrix_rank {tail[2]}/256")
    # matrix_rank 读到的是结构秩：第 49 层在全部样本上都 ≤0 的 ReLU 单元已死，
    # 第 50 层的输入（第 49 层 ReLU 输出）在 float64、极小容差下的精确秩就是上限。
    dead49 = int((outputs[48] <= 0).all(0).sum())
    exact = int(torch.linalg.matrix_rank(torch.relu(outputs[48]).double(), rtol=1e-9))
    s = spectrum(centered)
    gap = (s[tail[2] - 1] / s[0]).item(), (s[tail[2]] / s[0]).item()
    assert tail[2] == exact and gap[0] > 100 * gap[1]
    # 随深度增加，ReLU 网络把不同输入映射得越来越平行：样本间平均余弦趋向 1。
    cosines = []
    for i in (0, 9, 24, 49):
        unit = F.normalize(outputs[i], dim=1)
        n = unit.shape[0]
        cosines.append(((unit @ unit.T).sum() - n).item() / (n * n - n))
    assert cosines[-1] > 0.95
    print(f"[He 网络的秩] 第49层 {dead49}/256 个 ReLU 单元在 512 个样本上全为负，其 ReLU 输出的精确秩 {exact}；第50层中心化谱 "
          f"σ{tail[2]}/σ1 {gap[0]:.1e}，σ{tail[2] + 1}/σ1 {gap[1]:.1e}；第1/10/25/50层样本间平均余弦 "
          + " ".join(f"{c:.2f}" for c in cosines))
    spread = he_seed_spread()
    log_std = spread.log().std().item()
    outside = ((spread < 0.5) | (spread > 2)).float().mean().item()
    # 单层因子 ‖x_{l+1}‖²/‖x_l‖² 均值 1、方差约 5/n：log RMS 的均值约 −5L/(4n)、标准差约 √(5L/n)/2（L=49）。
    predicted, median = math.sqrt(5 * 49 / 256) / 2, math.exp(-5 * 49 / (4 * 256))
    assert 0.6 < log_std / predicted < 1.4 and spread.median() < 1
    print(f"[He 种子分布] 100 个种子第50层 RMS/理论：中位数 {spread.median().item():.2f}（估算 {median:.2f}），"
          f"(RMS/理论)² 均值 {spread.square().mean().item():.2f}，log 标准差 {log_std:.2f}（估算 {predicted:.2f}），"
          f"范围 {spread.min().item():.2f}–{spread.max().item():.2f}，落在 2 倍带外 {outside:.0%}")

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


def report_rank():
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

    result = {}
    for scale, pre_ln, name in [(None, False, "纯注意力"), (1.0, False, "残差 α=1"),
                                (1 / math.sqrt(48), False, "残差 α=1/√48"), (1.0, True, "Pre-LN α=1")]:
        log = attention_stack(scale, pre_ln)
        result[name] = log
        print(f"[秩坍缩] {name:10s} erank 第0/1/2/8/48层 "
              + " ".join(f"{log['erank'][i]:.1f}" for i in (0, 1, 2, 8, 48))
              + f"；第48层中心化 erank {log['centered'][48]:.1f}  相对残差 {log['residual'][48]:.2e}  "
              + f"‖X‖ {log['norm'][48]:.2e}  最大|logit| {log['max_logit'][48]:.2e}")
    # 第 0 层是随机输入本身：T=64 个样本下 erank 的有限样本上限，作对照。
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


def main() -> None:
    report_initial_loss()
    report_dependency()
    report_signal()
    report_rank()
    report_dead_units()


if __name__ == "__main__":
    main()
