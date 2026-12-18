"""9.5 新增的优化动态诊断：Adam 的 ε 地板、Hutchinson 迹、SLQ 谱密度与线性模式连通性，逐项对照理论值或精确值。"""

import copy
import math

import torch
from torch.func import functional_call, grad, hessian, jvp, vmap
from torch.nn import functional as F

# 单线程使逐位结果在多次运行间一致。
torch.set_num_threads(1)


def adam_eps_floor(scale, eps, consistent, steps=200, lr=1e-3):
    """把人工梯度整体乘以 scale 喂给 AdamW，返回最后一步逐坐标更新的 RMS（以 lr 为单位）。"""
    torch.manual_seed(0)
    p = torch.zeros(4096, requires_grad=True)
    opt = torch.optim.AdamW([p], lr=lr, eps=eps, weight_decay=0.0)
    for _ in range(steps):
        before = p.detach().clone()
        noise = torch.randn(4096)
        # 方向一致：g=scale·(1+0.01·N(0,1))；噪声主导：g=scale·N(0,1)。
        p.grad = scale * (1.0 + 0.01 * noise) if consistent else scale * noise
        opt.step()
    return ((p.detach() - before).pow(2).mean().sqrt() / lr).item()


def eps_floor_theory(scale, eps, consistent, beta1=0.9):
    """本章推导：√v̂≈scale，更新 RMS/lr≈c·scale/(scale+ε)，c=1（方向一致）或 √((1−β1)/(1+β1))（噪声主导）。"""
    c = 1.0 if consistent else math.sqrt((1 - beta1) / (1 + beta1))
    return c * scale / (scale + eps)


def scaled_loss_training(c, eps, steps=100, lr=3e-3):
    """把交叉熵乘以 c 后用 Adam 训练 32-64-64-4 MLP；返回首步、末步逐层权重梯度 RMS 与未缩放的最终损失。"""
    torch.manual_seed(0)
    x = torch.randn(512, 32)
    # 4 类标签由两组输入坐标之和的符号决定。
    y = (x[:, :8].sum(1) > 0).long() + 2 * (x[:, 8:16].sum(1) > 0).long()
    torch.manual_seed(1)
    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64),
                                torch.nn.ReLU(), torch.nn.Linear(64, 4))
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=eps)
    weights = [m.weight for m in model if isinstance(m, torch.nn.Linear)]
    for t in range(steps):
        opt.zero_grad()
        (c * F.cross_entropy(model(x), y)).backward()
        rms = [w.grad.pow(2).mean().sqrt().item() for w in weights]
        if t == 0:
            first = rms
        opt.step()
    with torch.no_grad():
        return first, rms, F.cross_entropy(model(x), y).item()


def classifier_loss(classes=5, n=1000, d=20, width=32, steps=100):
    """5 类重叠高斯簇上用 Adam 训练 100 步的 20-32-5 tanh MLP；返回扁平参数（837 个，float64）上的全批量交叉熵。"""
    torch.manual_seed(0)
    means = 0.3 * torch.randn(classes, d, dtype=torch.float64)
    y = torch.arange(n) % classes
    x = means[y] + torch.randn(n, d, dtype=torch.float64)
    model = torch.nn.Sequential(torch.nn.Linear(d, width), torch.nn.Tanh(), torch.nn.Linear(width, classes)).double()
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(model(x), y).backward()
        opt.step()
    shapes = {name: p.shape for name, p in model.named_parameters()}
    theta = torch.cat([p.detach().flatten() for p in model.parameters()])

    def loss_fn(flat):
        params, i = {}, 0
        for name, shape in shapes.items():
            params[name] = flat[i:i + shape.numel()].view(shape)
            i += shape.numel()
        return F.cross_entropy(functional_call(model, params, (x,)), y)

    return loss_fn, theta


def batched_hvp(loss_fn, theta):
    """vmap(jvp(grad(L)))：一次求一批方向 V（k×P）的 Hessian-向量积，不构造 Hessian。"""
    return vmap(lambda v: jvp(grad(loss_fn), (theta,), (v,))[1])


def hutchinson(hvps, probes):
    """每个探针 z（E[zzᵀ]=I）给出 tr(H) 的一个无偏样本 zᵀHz；返回逐探针的值。"""
    return (probes * hvps(probes)).sum(1)


def lanczos(hvps, v0, m, reorth=True):
    """对 k 个起始向量并行做 m 步 Lanczos；返回 T 的特征值（求积节点，k×m）与特征向量首分量的平方（权重）。"""
    q = v0 / v0.norm(dim=1, keepdim=True)
    basis, alphas, betas = [q], [], []
    q_prev, beta = torch.zeros_like(q), torch.zeros(len(q), dtype=q.dtype)
    for _ in range(m):
        w = hvps(basis[-1])
        alpha = (w * basis[-1]).sum(1)
        w = w - alpha[:, None] * basis[-1] - beta[:, None] * q_prev
        if reorth:
            # 完全重正交化：对已有的全部 Lanczos 向量做两遍 Gram–Schmidt。
            stack = torch.stack(basis)
            for _ in range(2):
                w = w - torch.einsum("jk,jkp->kp", torch.einsum("jkp,kp->jk", stack, w), stack)
        beta = w.norm(dim=1)
        alphas.append(alpha)
        betas.append(beta)
        q_prev = basis[-1]
        basis.append(w / beta[:, None])
    a, b = torch.stack(alphas, 1), torch.stack(betas[:-1], 1)
    tri = torch.diag_embed(a) + torch.diag_embed(b, 1) + torch.diag_embed(b, -1)
    nodes, vecs = torch.linalg.eigh(tri)
    return nodes, vecs[:, 0, :].pow(2)


def smoothed_density(nodes, weights, grid, sigma):
    """φ_σ(t)=Σ_i w_i·N(t; λ_i, σ²)，nodes 与 weights 为 k×m 时对 k 个探针取平均。"""
    kernel = torch.exp(-(grid - nodes[..., None]) ** 2 / (2 * sigma**2)) / (sigma * math.sqrt(2 * math.pi))
    return (weights.unsqueeze(-2) @ kernel).reshape(-1, len(grid)).mean(0)


def teacher_task(n=4000, d=20, classes=4):
    """4 个隐藏单元的 tanh 教师网络给 4 类标签；返回训练集与 2000 个测试样本。"""
    torch.manual_seed(0)
    w, v = torch.randn(d, 4), torch.randn(4, classes)
    x, x_test = torch.randn(n, d), torch.randn(2000, d)
    return x, (torch.tanh(x @ w) @ v).argmax(1), x_test, (torch.tanh(x_test @ w) @ v).argmax(1)


def student(seed, width=128):
    """20-128-128-4 ReLU MLP；seed 决定初始化。"""
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(20, width), torch.nn.ReLU(), torch.nn.Linear(width, width),
                               torch.nn.ReLU(), torch.nn.Linear(width, 4))


def sgd_train(model, task, steps, data_seed, lr=0.05):
    """SGD（动量 0.9，批量 64）；data_seed 只决定小批量的抽样顺序，即 SGD 噪声。"""
    x, y = task[0], task[1]
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    gen = torch.Generator().manual_seed(data_seed)
    for _ in range(steps):
        idx = torch.randint(0, len(x), (64,), generator=gen)
        opt.zero_grad()
        F.cross_entropy(model(x[idx]), y[idx]).backward()
        opt.step()
    return model


def interpolate(model_a, model_b, x, y, points=11):
    """沿 (1−α)θ_a+αθ_b 取 11 个 α，返回 (x, y) 上的误差与交叉熵。"""
    errors, losses = [], []
    probe = copy.deepcopy(model_a)
    for alpha in torch.linspace(0, 1, points):
        with torch.no_grad():
            for p, pa, pb in zip(probe.parameters(), model_a.parameters(), model_b.parameters()):
                p.copy_((1 - alpha) * pa + alpha * pb)
            logits = probe(x)
        errors.append((logits.argmax(1) != y).float().mean().item())
        losses.append(F.cross_entropy(logits, y).item())
    return errors, losses


def barrier(values):
    """Frankle 等的壁垒：路径上的最大值减去两端平均。"""
    return max(values) - 0.5 * (values[0] + values[-1])


def report_eps_floor():
    """9.5.1：梯度 RMS 掉到 ε 附近时 Adam 更新塌缩；ε=1e-15 作对照。"""
    scales = [1e-4, 1e-7, 1e-8, 1e-9, 1e-10]
    for consistent in (True, False):
        measured = [adam_eps_floor(s, 1e-8, consistent) for s in scales]
        theory = [eps_floor_theory(s, 1e-8, consistent) for s in scales]
        control = [adam_eps_floor(s, 1e-15, consistent) for s in scales]
        assert all(abs(m / t - 1) < 0.01 for m, t in zip(measured, theory))
        assert max(control) / min(control) < 1.001
        name = "方向一致" if consistent else "噪声主导"
        print(f"[ε 地板] {name}，梯度尺度", " ".join(f"{s:.0e}" for s in scales), "：ε=1e-8 更新 RMS/lr",
              " ".join(f"{v:.4f}" for v in measured), "；理论", " ".join(f"{v:.4f}" for v in theory),
              "；ε=1e-15", " ".join(f"{v:.4f}" for v in control))
    # 同一网络把损失乘以 c：没有 ε 时 Adam 对 c 不变；ε=1e-8 时拐点在 c·RMS(g)≈ε。
    finals, controls = [], []
    for c in (1.0, 1e-4, 1e-6, 1e-8):
        first, last, final = scaled_loss_training(c, 1e-8)
        controls.append(scaled_loss_training(c, 1e-15)[2])
        finals.append(final)
        print(f"[ε 地板] 损失乘 {c:.0e}：首步逐层梯度 RMS", " ".join(f"{v:.1e}" for v in first), "，末步",
              " ".join(f"{v:.1e}" for v in last), f"；100 步后损失 ε=1e-8 {final:.4f}，ε=1e-15 {controls[-1]:.4f}")
    spread = max(controls) - min(controls)
    assert finals[0] < 0.01 and finals[-1] > 0.95 * math.log(4) and spread < 1e-4
    print(f"[ε 地板] 初始损失 ln 4 = {math.log(4):.4f}；ε=1e-15 时四个 c 的最终损失极差 {spread:.1e}")


def report_hessian_trace_and_density():
    """9.5.3：Hutchinson 迹与 SLQ 谱密度，对照完整 Hessian 的 eigh。"""
    loss_fn, theta = classifier_loss()
    size = theta.numel()
    full = hessian(loss_fn)(theta)
    eigvals, eigvecs = torch.linalg.eigh(full)
    trace = eigvals.sum().item()
    hvps = batched_hvp(loss_fn, theta)
    gen = torch.Generator().manual_seed(1)
    # Rademacher 探针的方差是 2Σ_{i≠j}H_ij²，高斯探针是 2‖H‖_F²（PyHessian §III.B 的估计量，方差为标准结论）。
    rademacher = torch.randint(0, 2, (1000, size), generator=gen).double() * 2 - 1
    gaussian = torch.randn(1000, size, generator=gen, dtype=torch.float64)
    est_r, est_g = hutchinson(hvps, rademacher), hutchinson(hvps, gaussian)
    var_r = 2 * (full.pow(2).sum() - full.diag().pow(2).sum()).item()
    var_g = 2 * full.pow(2).sum().item()
    # 1000 个探针时样本方差的相对标准误约 4.5%；容差 10% 足以区分两个公式（二者差约 19%）。
    assert abs(est_r.var().item() / var_r - 1) < 0.10 and abs(est_g.var().item() / var_g - 1) < 0.10
    assert abs(est_r.mean().item() - trace) < 4 * math.sqrt(var_r / 1000)
    print(f"[Hutchinson] P={size}，精确迹 {trace:.4f}；单探针方差 Rademacher {est_r.var().item():.3f}"
          f"（理论 {var_r:.3f}），高斯 {est_g.var().item():.3f}（理论 {var_g:.3f}）")
    print("[Hutchinson] Rademacher 前 k 个探针：", "  ".join(
        f"k={k} {est_r[:k].mean().item():.3f}±{est_r[:k].std().item() / math.sqrt(k):.3f}" for k in (10, 100, 1000)))

    # SLQ：先固定一个探针 v，看求积误差随 m 的衰减；它的精确目标是 φ^(v)(t)=Σ_i (q_iᵀv)² N(t; λ_i, σ²)。
    lam_max = eigvals[-1].item()
    sigma = 0.01 * lam_max
    grid = torch.linspace(eigvals[0].item() - 0.05 * lam_max, 1.05 * lam_max, 4001, dtype=torch.float64)
    dt = (grid[1] - grid[0]).item()
    starts = torch.randn(10, size, generator=gen, dtype=torch.float64)
    unit = starts / starts.norm(dim=1, keepdim=True)
    exact_per_probe = smoothed_density(eigvals[None], (unit @ eigvecs).pow(2), grid, sigma)
    exact_v0 = smoothed_density(eigvals[None], (unit[:1] @ eigvecs).pow(2), grid, sigma)
    quad = {}
    for m in (10, 30, 80):
        nodes, weights = lanczos(hvps, starts[:1], m)
        quad[m] = (smoothed_density(nodes, weights, grid, sigma) - exact_v0).abs().sum().item() * dt
    # 再用 k=10 个探针、m=80 估计整体谱密度，与完整特征值的平滑密度对照。
    exact = smoothed_density(eigvals[None], torch.full((1, size), 1.0 / size, dtype=torch.float64), grid, sigma)
    nodes, weights = lanczos(hvps, starts, 80)
    slq = smoothed_density(nodes, weights, grid, sigma)
    l1_total = (slq - exact).abs().sum().item() * dt
    l1_sampling = (exact_per_probe - exact).abs().sum().item() * dt
    assert quad[10] > 100 * quad[80] and quad[80] < 1e-6 and abs(l1_total - l1_sampling) < 1e-6
    print(f"[SLQ] σ=0.01·λ_max，单探针求积 L1 误差 m=10/30/80：{quad[10]:.1e} {quad[30]:.1e} {quad[80]:.1e}；"
          f"k=10、m=80 的 L1 {l1_total:.4f}，其中抽样误差（精确 φ^(v) 的 10 探针平均）{l1_sampling:.4f}")
    # 离群值：Ritz 值（节点）直接给出顶端特征值；它们在密度里的权重只有约 1/P。
    top_exact = eigvals.flip(0)[:6].tolist()
    top_ritz = nodes[0].flip(0)[:6].tolist()
    top_weight = weights[:, -1].mean().item()
    window = 0.05 * lam_max
    bulk_exact = (eigvals.abs() < window).double().mean().item()
    bulk_slq = (weights * (nodes.abs() < window)).sum(1).mean().item()
    assert max(abs(a - b) for a, b in zip(top_exact, top_ritz)) < 1e-8 and 0.2 < top_weight * size < 5
    print("[SLQ] 精确前 6 个特征值", " ".join(f"{v:.4f}" for v in top_exact), "；第 1 个探针的 Ritz 值",
          " ".join(f"{v:.4f}" for v in top_ritz), f"；λ_max 节点的平均权重 {top_weight:.1e}（1/P={1 / size:.1e}）")
    print(f"[SLQ] |λ|<0.05·λ_max 的比例：精确 {bulk_exact:.3f}，SLQ {bulk_slq:.3f}；"
          f"负特征值占 {(eigvals < 0).double().mean().item():.3f}，其绝对值之和 {eigvals[eigvals < 0].abs().sum().item():.3f}，"
          f"正特征值之和 {eigvals[eigvals > 0].sum().item():.3f}")
    # 对照：不做重正交化，有限精度下 λ_max 被重复报告（“幽灵”特征值）。
    ghost, _ = lanczos(hvps, starts[:1], 80, reorth=False)
    clean, _ = lanczos(hvps, starts[:1], 80, reorth=True)
    copies = lambda ritz: int((ritz[0] - lam_max).abs().lt(1e-6 * lam_max).sum())
    assert copies(ghost) >= 2 and copies(clean) == 1
    print(f"[SLQ] m=80 时等于 λ_max 的 Ritz 值个数：不重正交化 {copies(ghost)}，完全重正交化 {copies(clean)}；"
          "不重正交化的前 6 个 Ritz 值", " ".join(f"{v:.4f}" for v in ghost[0].flip(0)[:6].tolist()))
    # 幽灵副本只影响 Ritz 值的重数：Gauss 求积把 λ_max 的权重分给各副本，平滑密度与 λ_max 处的总权重几乎不变。
    g_nodes, g_weights = lanczos(hvps, starts, 80, reorth=False)
    l1_ghost = (smoothed_density(g_nodes, g_weights, grid, sigma) - exact).abs().sum().item() * dt
    at_top = lambda n, w: (w * (n - lam_max).abs().lt(1e-6 * lam_max)).sum(1).mean().item()
    w_ghost, w_clean = at_top(g_nodes, g_weights), at_top(nodes, weights)
    assert abs(l1_ghost - l1_total) < 1e-6 and abs(w_ghost / w_clean - 1) < 1e-3
    print(f"[SLQ] k=10、m=80 不重正交化：密度 L1 {l1_ghost:.4f}（重正交化 {l1_total:.4f}）；"
          f"λ_max 处各副本权重之和的探针平均 {w_ghost:.2e}（重正交化 {w_clean:.2e}）")


def report_mode_connectivity():
    """9.5.5：同一初始化、不同数据顺序 vs 不同初始化，沿线性插值的测试误差壁垒。"""
    task = teacher_task()
    pairs = {"不同初始化": [((1, 10), (2, 11)), ((3, 12), (4, 13))],
             "同一初始化": [((1, 20), (1, 21)), ((3, 22), (3, 23))]}
    results = {}
    for name, runs in pairs.items():
        for (seed_a, data_a), (seed_b, data_b) in runs:
            model_a = sgd_train(student(seed_a), task, 1000, data_a)
            model_b = sgd_train(student(seed_b), task, 1000, data_b)
            errors, losses = interpolate(model_a, model_b, task[2], task[3])
            results.setdefault(name, []).append((barrier(errors), barrier(losses), errors))
    for name, rows in results.items():
        print(f"[LMC] {name}：误差壁垒", " ".join(f"{100 * r[0]:.1f}" for r in rows), "个百分点；损失壁垒",
              " ".join(f"{r[1]:.3f}" for r in rows), "；第 1 对沿 α=0,0.1,…,1 的测试误差",
              " ".join(f"{e:.3f}" for e in rows[0][2]))
    # Frankle 等以 2% 为稳定阈值。
    assert all(r[0] > 0.02 for r in results["不同初始化"]) and all(r[0] < 0.02 for r in results["同一初始化"])
    # 1D 插值的另一种用法：从初始化走到解（Goodfellow 等），看路径上的训练损失是否单调下降。
    init = student(1)
    _, path = interpolate(init, sgd_train(student(1), task, 1000, 10), task[0], task[1])
    rises = sum(b > a for a, b in zip(path, path[1:]))
    assert rises == 0 and path[-1] < 0.1 * path[0]
    print("[1D 插值] 初始化→解的训练损失", " ".join(f"{v:.3f}" for v in path), f"；上升 {rises} 次")


def main() -> None:
    report_eps_floor()
    report_hessian_trace_and_density()
    report_mode_connectivity()


if __name__ == "__main__":
    main()
