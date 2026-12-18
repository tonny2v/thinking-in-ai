"""9.5 的诊断实验：逐层更新幅度、Adam 稳态更新、梯度噪声尺度与梯度多样性、Hessian 曲率、稳定性边缘与 loss spike 跳步。"""

import math

import torch
from torch.func import grad, hessian, jvp, vmap
from torch.nn import functional as F

# 单线程使逐位结果在多次运行间一致。
torch.set_num_threads(1)


def adam_update_rms(consistent, steps=400, lr=1e-3):
    """喂 400 步人工梯度给 AdamW，返回最后一步逐坐标更新的 RMS（以 lr 为单位）。"""
    # 只喂人工梯度：噪声主导时 g~N(0,1)，一致方向时 g=1+0.01·N(0,1)。
    torch.manual_seed(0)
    p = torch.zeros(4096, requires_grad=True)
    opt = torch.optim.AdamW([p], lr=lr, weight_decay=0.0)
    for _ in range(steps):
        before = p.detach().clone()
        noise = torch.randn(4096)
        p.grad = 1.0 + 0.01 * noise if consistent else noise
        opt.step()
    # 返回最后一步逐坐标更新的 RMS，以 lr 为单位。
    return ((p.detach() - before).pow(2).mean().sqrt() / lr).item()


def layer_update_ratios(opt_name, depth=6, steps=20):
    """6 层 sigmoid MLP 训练 20 步，返回最后一步逐层的 ‖ΔW‖/‖W‖。"""
    # 6 层 sigmoid MLP：SGD 下梯度逐层衰减，Adam 的逐坐标归一化会抹平它。
    torch.manual_seed(0)
    x, y = torch.randn(256, 16), torch.randint(0, 4, (256,))
    dims = [16] + [64] * (depth - 1) + [4]
    layers = [torch.nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])]
    model = torch.nn.Sequential(*sum([[l, torch.nn.Sigmoid()] for l in layers], [])[:-1])
    if opt_name == "SGD":
        opt = torch.optim.SGD(model.parameters(), lr=0.5)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(steps):
        before = [l.weight.detach().clone() for l in layers]
        opt.zero_grad()
        F.cross_entropy(model(x), y).backward()
        opt.step()
    # ‖ΔW‖/‖W‖ 用优化器实际施加的更新，不是原始梯度。
    return [((l.weight.detach() - b).norm() / b.norm()).item() for l, b in zip(layers, before)]


def noise_scale(d=16, sigma=1.0, b_small=16, b_big=256, reps=2000):
    """线性回归上的 B_simple：闭式、逐样本精确值、两档 batch 估计，外加同一批逐样本梯度的梯度多样性 n·Δ_S。"""
    # 线性回归 y=x·w*+ε，x~N(0,I)；在固定 θ 处 δ=θ−w*，逐样本梯度 g=(x·θ−y)x。
    torch.manual_seed(0)
    w_star = torch.randn(d, dtype=torch.float64)
    theta = w_star + 0.25
    delta2 = 0.25**2 * d
    # Isserlis 定理给出 G=δ，Σ=(|δ|²+σ²)I+δδᵀ，故 B_simple=(d(|δ|²+σ²)+|δ|²)/|δ|²。
    closed = (d * (delta2 + sigma**2) + delta2) / delta2

    def sample(*shape):
        x = torch.randn(*shape, d, dtype=torch.float64)
        return x, x @ w_star + sigma * torch.randn(*shape, dtype=torch.float64)

    def loss(th, xi, yi):
        return 0.5 * (xi @ th - yi) ** 2

    # 精确法：vmap(grad) 求 20 万个逐样本梯度，直接算 tr(Σ)/|G|²。
    x, y = sample(200_000)
    per_example = vmap(grad(loss), in_dims=(None, 0, 0))(theta, x, y)
    g_mean = per_example.mean(0)
    exact = (per_example.var(0).sum() / g_mean.pow(2).sum()).item()
    diversity = gradient_diversity(per_example)
    # 两档 batch 估计（McCandlish et al. 2018 App. A.1 Eq. A.2）：分子、分母各自平均后再相除。
    norms = {}
    for b in (b_small, b_big):
        xb, yb = sample(reps, b)
        g_b = ((xb @ theta - yb).unsqueeze(-1) * xb).mean(1)
        norms[b] = g_b.pow(2).sum(-1).mean().item()
    g2 = (b_big * norms[b_big] - b_small * norms[b_small]) / (b_big - b_small)
    tr_sigma = (norms[b_small] - norms[b_big]) / (1 / b_small - 1 / b_big)
    return closed, exact, tr_sigma / g2, diversity


def gradient_diversity(per_example):
    """Yin 等的 n·Δ_S=n·Σ‖g_i‖²/‖Σg_i‖²，即逐样本梯度平方范数的均值除以平均梯度的平方范数。"""
    return (per_example.pow(2).sum(1).mean() / per_example.mean(0).pow(2).sum()).item()


def top_eigenvalue(loss_fn, theta, iters=200):
    """HVP 幂迭代求绝对值最大的 Hessian 特征值。"""
    # HVP = forward-over-reverse：jvp(grad(L))，不显式构造 Hessian。
    torch.manual_seed(0)
    v = torch.randn_like(theta)
    v /= v.norm()
    for _ in range(iters):
        hv = jvp(grad(loss_fn), (theta,), (v,))[1]
        lam = torch.dot(v, hv).item()
        v = hv / hv.norm()
    return lam


def tiny_mlp_loss():
    """4-8-1 tanh MLP 的 MSE，参数摊平成 49 维向量，float64。"""
    # 4-8-1 tanh MLP 的扁平参数向量（49 个），float64，MSE。
    torch.manual_seed(0)
    x = torch.randn(32, 4, dtype=torch.float64)
    y = torch.sin(x.sum(1, keepdim=True))

    def loss_fn(theta):
        w1, b1, w2, b2 = theta[:32].view(8, 4), theta[32:40], theta[40:48].view(1, 8), theta[48:]
        return 0.5 * ((torch.tanh(x @ w1.T + b1) @ w2.T + b2 - y) ** 2).mean()

    return loss_fn, torch.randn(49, dtype=torch.float64) * 0.5


def gd_on_quadratic(eta_times_lam, lam_max=10.0, steps=100):
    """二次型上走 100 步 GD，返回 L_T/L_0。"""
    # L=½θᵀAθ，A 的谱为 [10, 3, 1, 0.5]；GD 沿第 i 个特征方向每步乘 (1−ηλ_i)。
    torch.manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(4, 4, dtype=torch.float64))
    a = q @ torch.diag(torch.tensor([lam_max, 3.0, 1.0, 0.5], dtype=torch.float64)) @ q.T
    theta, eta = torch.ones(4, dtype=torch.float64), eta_times_lam / lam_max
    loss_0 = 0.5 * (theta @ a @ theta).item()
    for _ in range(steps):
        theta = theta - eta * (a @ theta)
    # 返回 L_T/L_0。
    return 0.5 * (theta @ a @ theta).item() / loss_0


def edge_of_stability(lr, steps=2000, every=500):
    """全批量 GD 训练 2000 步，每 500 步记录 λ_max；返回 λ_max 轨迹、末 loss 与最后 500 步的上升次数。"""
    # 全批量 GD，10-64-64-1 tanh MLP 回归 sin(Xw)，每 every 步用 30 次 HVP 估计 λ_max。
    torch.manual_seed(0)
    x = torch.randn(200, 10)
    y = torch.sin(x @ torch.randn(10, 1))
    torch.manual_seed(1)
    model = torch.nn.Sequential(torch.nn.Linear(10, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64),
                                torch.nn.Tanh(), torch.nn.Linear(64, 1))
    params = list(model.parameters())
    opt = torch.optim.SGD(params, lr=lr)
    trace, losses = [], []
    for t in range(steps + 1):
        loss = 0.5 * (model(x) - y).pow(2).mean()
        if t % every == 0:
            g = torch.autograd.grad(loss, params, create_graph=True)
            v = [torch.randn_like(p) for p in params]
            for _ in range(30):
                norm = torch.sqrt(sum((u * u).sum() for u in v))
                v = [u / norm for u in v]
                hv = torch.autograd.grad(g, params, grad_outputs=v, retain_graph=True)
                lam = sum((a * b).sum() for a, b in zip(hv, v)).item()
                v = list(hv)
            trace.append(lam)
        losses.append(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
    # 统计最后 500 步里 loss 上升的次数（EoS 下短期非单调）。
    ups = sum(b > a for a, b in zip(losses[-501:-1], losses[-500:]))
    return trace, losses[-1], ups


def llmc_skip_steps(stream, threshold=7.0, window=128):
    """按 llm.c 的规则对 loss 序列做 z 分数跳步，返回被跳过的步与各步 z 值。"""
    # 仿 llm.c outlier_detector.h：新值先入窗（窗口 128、总体方差）再算 z；
    # train_gpt2.cu 先更新检测器再判断是否跳步，所以被跳过的值也留在窗口里。
    buf, skipped, zs = [], [], {}
    for t, value in enumerate(stream):
        buf.append(value)
        if len(buf) <= window:
            continue
        buf.pop(0)
        mean = sum(buf) / window
        std = math.sqrt(sum(b * b for b in buf) / window - mean * mean)
        z = (value - mean) / std
        zs[t] = z
        if z > threshold:
            skipped.append(t)
    return skipped, zs


def report_update_size():
    """9.5.1：Adam 稳态更新幅度，以及同一 sigmoid 深网在 SGD 与 AdamW 下的逐层更新比。"""
    noisy, steady = adam_update_rms(False), adam_update_rms(True)
    theory = math.sqrt((1 - 0.9) / (1 + 0.9))
    assert abs(noisy - theory) < 0.02 and steady > 0.95
    print(f"[Adam 稳态] AdamW 稳态更新 RMS/lr：噪声主导 {noisy:.3f}（理论 √((1−β1)/(1+β1))={theory:.3f}），方向一致 {steady:.3f}")
    # 同一 sigmoid 深网，SGD 的逐层比值跨数个量级，AdamW 的比值近乎齐平。
    sgd, adam = layer_update_ratios("SGD"), layer_update_ratios("AdamW")
    assert max(sgd) / min(sgd) > 100 and max(adam) / min(adam) < 10
    print("[更新比] 逐层 ‖ΔW‖/‖W‖，SGD lr=0.5：", " ".join(f"{r:.1e}" for r in sgd))
    print("[更新比] 逐层 ‖ΔW‖/‖W‖，AdamW lr=1e-3：", " ".join(f"{r:.1e}" for r in adam))


def report_noise_scale():
    """9.5.2：梯度噪声尺度的闭式、逐样本精确值与两档 batch 估计；梯度多样性应等于 1+B_simple。"""
    closed, exact, estimate, diversity = noise_scale()
    assert abs(exact / closed - 1) < 0.03 and abs(estimate / closed - 1) < 0.1
    print(f"[噪声尺度] B_simple：闭式 {closed:.1f}，逐样本梯度 {exact:.1f}，两档 batch 估计 {estimate:.1f}")
    # 本章推导：mean‖g_i‖²=‖ḡ‖²+tr(Σ)，故 n·Δ_S=1+tr(Σ)/‖ḡ‖²（Σ 取总体方差）。
    assert abs(diversity - (1 + exact)) < 1e-3
    print(f"[梯度多样性] 同一批 20 万个逐样本梯度：n·Δ_S {diversity:.1f}，1+B_simple（闭式）{1 + closed:.1f}")


def report_curvature():
    """9.5.3–9.5.4：HVP 幂迭代对照完整 Hessian，再看 η 跨过 2/λ_max 前后的 GD 与稳定性边缘。"""
    loss_fn, theta = tiny_mlp_loss()
    exact_top = torch.linalg.eigvalsh(hessian(loss_fn)(theta))[-1].item()
    power_top = top_eigenvalue(loss_fn, theta)
    assert abs(power_top / exact_top - 1) < 1e-6
    print(f"[HVP 幂迭代] 49 参数 MLP 的 λ_max：完整 Hessian {exact_top:.6f}，HVP 幂迭代 {power_top:.6f}")
    below, above = gd_on_quadratic(1.9), gd_on_quadratic(2.1)
    assert below < 1e-6 and above > 1e6
    print(f"[2/η] 二次型 GD 100 步的 L_T/L_0：η=1.9/λ_max 时 {below:.1e}，η=2.1/λ_max 时 {above:.1e}")
    # η=0.05 时 λ_max 渐进变尖但始终低于 2/η；η=0.4 时 λ_max 停在 2/η 附近。
    for lr in (0.05, 0.4):
        trace, final, ups = edge_of_stability(lr)
        print(f"[EoS] 全批量 GD η={lr}（2/η={2 / lr:.0f}）：λ_max 每 500 步", " ".join(f"{v:.1f}" for v in trace),
              f"；末 loss {final:.4f}，最后 500 步上升 {ups} 次")
        if lr == 0.05:
            assert trace[-1] > 3 * trace[0] and trace[-1] < 0.6 * 2 / lr and ups == 0
        else:
            assert trace[0] < 0.6 * 2 / lr and abs(trace[-1] / (2 / lr) - 1) < 0.05 and ups > 100


def report_spike_skip():
    """9.5.5：下降趋势加噪声的合成 loss 上，llm.c 式 7σ 跳步能抓到哪些尖峰。"""
    # 早期 t=300 有趋势，t=1200 孤立 spike，t=1400–1403 连续 spike。
    torch.manual_seed(0)
    noise = [torch.randn(()).item() for _ in range(1500)]
    stream = [2 + 3 * math.exp(-t / 400) + 0.02 * n for t, n in enumerate(noise)]
    events = [(300, 0.3), (1000, 0.08), (1200, 0.3), (1400, 0.3), (1401, 0.3), (1402, 0.3), (1403, 0.3)]
    for t, bump in events:
        stream[t] += bump
    skipped, zs = llmc_skip_steps(stream)
    # t=300 的盲区：不加尖峰时，下降趋势让窗口均值落后于当前值，σ 也被趋势撑大。
    clean = [2 + 3 * math.exp(-t / 400) + 0.02 * n for t, n in enumerate(noise)]
    window = clean[173:301]
    lag = sum(window) / 128 - clean[300]
    sigma = math.sqrt(sum(v * v for v in window) / 128 - (sum(window) / 128) ** 2)
    # 趋势抬高 σ 的早期 spike 与连续 spike 的后段都逃过阈值。
    assert {1200, 1400} <= set(skipped) and not {300, 1000, 1402, 1403} & set(skipped)
    print("[跳步] 7σ 跳步（窗口 128）：跳过", skipped, "；注入点 z 值",
          " ".join(f"t={t}:{zs[t]:.1f}" for t, _ in events), f"；单点 z 上界 √127={math.sqrt(127):.2f}")
    assert lag > 0.3 / 2 and sigma > 5 * 0.02
    print(f"[跳步] t=300 无尖峰时：窗口均值比当前值高 {lag:.3f}，窗口 σ {sigma:.3f}，z {-lag / sigma:.2f}")


def main() -> None:
    report_update_size()
    report_noise_scale()
    report_curvature()
    report_spike_skip()


if __name__ == "__main__":
    main()
