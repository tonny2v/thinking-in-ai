"""训练前检查与对照实验：初始损失、反传依赖、hook、gradcheck、参数单元测试、负对照、续训一致性与多种子消融，全部在 CPU 上核对。"""

import io
import itertools
import math
import statistics
import warnings

import torch
from torch import nn
from torch.autograd import gradcheck, gradgradcheck
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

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


def hook_audit(use_checkpoint, early_stop=True):
    """用 capture 收集各 Linear 的输出、用 full backward hook 收集输出梯度；返回前向 hook 触发次数、梯度是否等于解析值、拆钩后残留数。"""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 4))
    outputs, remove = capture(model, nn.Linear)
    grads = []
    handles = [m.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
               for m in model if isinstance(m, nn.Linear)]
    x = torch.randn(64, 16, requires_grad=True)
    # 激活检查点在反向时重算前向，被重算的模块会再触发一次前向 hook；
    # 非重入检查点默认在算出最后一个需要保存的张量后提前停止重算。
    out = checkpoint(model, x, use_reentrant=False, early_stop=early_stop) if use_checkpoint else model(x)
    loss = out.square().mean()
    loss.backward()
    calls = len(outputs)
    # 真值：不挂钩时最后一层输出的梯度 = 2·out/numel。
    exact = 2 * out.detach() / out.numel()
    grad_ok = torch.allclose(grads[0], exact)
    remove()
    for h in handles:
        h.remove()
    left = sum(len(m._forward_hooks) + len(m._backward_hooks) for m in model.modules())
    return calls, grad_ok, left


class RMSNormFn(torch.autograd.Function):
    """y = x · w / r，r = sqrt(mean(x²) + 1e-6)。bug="drop_term" 漏掉 r 对 x 的依赖；bug="save_r" 把前向的中间量 r 存下来在反向里复用。"""

    @staticmethod
    def forward(ctx, x, w, bug):
        r = (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
        # 只保存输入；save_r 版本另存中间量 r，它在前向里不带计算图，二阶导看不到 r 对 x 的依赖。
        if bug == "save_r":
            ctx.save_for_backward(x, w, r)
        else:
            ctx.save_for_backward(x, w)
        ctx.bug = bug
        return x * w / r

    @staticmethod
    def backward(ctx, g):
        if ctx.bug == "save_r":
            x, w, r = ctx.saved_tensors
        else:
            x, w = ctx.saved_tensors
            r = (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
        gw = g * w
        gx = gw / r
        if ctx.bug != "drop_term":
            # 正确的第二项：-x · Σ(g·w·x) / (d · r³)，来自 r 对 x 的依赖。
            gx = gx - x * (gw * x).sum(-1, keepdim=True) / (x.shape[-1] * r.pow(3))
        return gx, (g * x / r).sum(0), None


def rmsnorm_checks(bug):
    """float64 下对三个版本跑 gradcheck 与 gradgradcheck；返回两个布尔值。"""
    torch.manual_seed(0)
    x = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    w = torch.randn(8, dtype=torch.float64, requires_grad=True)
    fn = lambda x, w: RMSNormFn.apply(x, w, bug)
    first = gradcheck(fn, (x, w), raise_exception=False)
    second = gradgradcheck(fn, (x, w), raise_exception=False)
    return first, second


def jacobian_gap(bug):
    """手工中心差分（h=1e-6，float64）构造对 x 的 Jacobian，与自定义 backward 给出的 Jacobian 比较最大绝对差。"""
    torch.manual_seed(0)
    x = torch.randn(4, 8, dtype=torch.float64)
    w = torch.randn(8, dtype=torch.float64)
    f = lambda t: RMSNormFn.apply(t, w, bug).flatten()
    h, n = 1e-6, x.numel()
    numeric = torch.stack([(f(x + h * e) - f(x - h * e)) / (2 * h)
                           for e in torch.eye(n, dtype=torch.float64).view(n, *x.shape)], 1)
    xg = x.clone().requires_grad_()
    out = f(xg)
    analytic = torch.stack([torch.autograd.grad(out, xg, v, retain_graph=True)[0].flatten()
                            for v in torch.eye(out.numel(), dtype=torch.float64)])
    return (numeric - analytic).abs().max().item(), numeric.abs().max().item()


def fd_error_curve(dtype, hs, directions=16):
    """方向导数的中心差分相对误差随步长 h 的变化，对 16 个随机方向取中位数；参考值用 float64 的解析梯度。"""
    torch.manual_seed(0)
    x64, w64 = torch.randn(4, 8, dtype=torch.float64), torch.randn(8, dtype=torch.float64)
    c64, vs = torch.randn(4, 8, dtype=torch.float64), torch.randn(directions, 4, 8, dtype=torch.float64)
    xg = x64.clone().requires_grad_()
    (RMSNormFn.apply(xg, w64, None) * c64).sum().backward()
    exact = (xg.grad * vs).sum((1, 2))
    x, w, c = (t.to(dtype) for t in (x64, w64, c64))
    f = lambda t: (RMSNormFn.apply(t, w, None) * c).sum().item()
    curve = []
    for h in hs:
        numeric = torch.tensor([(f(x + h * v.to(dtype)) - f(x - h * v.to(dtype))) / (2 * h) for v in vs],
                               dtype=torch.float64)
        curve.append(((numeric - exact).abs() / exact.abs()).median().item())
    return curve


def train_with_rmsnorm(bug, steps=300):
    """同一个小网络分别用正确与漏项的 RMSNorm 反向训练，返回初始与最终训练损失，以及第一步 lin1 的梯度。"""
    torch.manual_seed(0)
    x = torch.randn(256, 16)
    y = (x @ torch.randn(16, 4)).argmax(-1)
    lin1, lin2 = nn.Linear(16, 32), nn.Linear(32, 4)
    w = nn.Parameter(torch.ones(32))
    opt = torch.optim.SGD([*lin1.parameters(), *lin2.parameters(), w], lr=0.1)
    losses, first_grad = [], None
    for _ in range(steps):
        loss = F.cross_entropy(lin2(torch.relu(RMSNormFn.apply(lin1(x), w, bug))), y)
        opt.zero_grad()
        loss.backward()
        if first_grad is None:
            # 只有 RMSNorm 之前的 lin1 受漏项影响；lin2 与 w 的梯度两版完全相同。
            first_grad = torch.cat([lin1.weight.grad.flatten(), lin1.bias.grad])
        opt.step()
        losses.append(loss.item())
    return losses[0], losses[-1], first_grad


class Blocks(nn.Module):
    """三层 MLP 加读出头。bug="plain_list" 用 Python list 存子层（参数未注册）；bug="detach" 在第二层后截断计算图；
    bug="zero_mask" 在第二层后乘一个误用 torch.zeros 建的掩码（梯度存在但全为零）。"""

    def __init__(self, bug=None):
        super().__init__()
        layers = [nn.Linear(16, 16) for _ in range(3)]
        self.layers = layers if bug == "plain_list" else nn.ModuleList(layers)
        self.head = nn.Linear(16, 4)
        self.register_buffer("mask", torch.zeros(16) if bug == "zero_mask" else torch.ones(16))
        self.bug = bug

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = torch.relu(layer(x))
            if i == 1:
                x = x.detach() if self.bug == "detach" else x * self.mask
        return self.head(x)


def graph_leaves(loss):
    """从 loss.grad_fn 沿 next_functions 遍历计算图，收集 AccumulateGrad 节点挂着的叶子张量。"""
    seen, stack, leaves = set(), [loss.grad_fn], {}
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        if hasattr(node, "variable"):
            leaves[id(node.variable)] = node.variable
        stack += [f for f, _ in node.next_functions]
    return leaves


def unit_tests(bug):
    """单元测试：图中叶子都已注册；第一次反传后每个参数都有非零梯度；一步训练后每个参数都变了；50 步过拟合同一小批次。"""
    torch.manual_seed(0)
    model = Blocks(None if bug == "late_head" else bug)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01)
    if bug == "late_head":
        # 微调中常见的顺序错误：先建优化器，再换分类头；新头已注册、有梯度，却不在优化器里。
        model.head = nn.Linear(16, 4)
    x, y = torch.randn(32, 16), torch.randint(4, (32,))
    registered = {id(p) for p in model.parameters()}
    unregistered = len(set(graph_leaves(F.cross_entropy(model(x), y))) - registered)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    loss = F.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    # 梯度测试：None（不在图里）和全零（在图里但被掩掉）都算失败。
    no_grad = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.any()]
    opt.step()
    # 单步训练测试：逐个比较走一步前后的参数。
    unchanged = [n for n, p in model.named_parameters() if torch.equal(p, before[n])]
    first = loss.item()
    for _ in range(49):
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return unregistered, no_grad, unchanged, first, loss.item()


def overfit_tiny_batch(double_softmax, classes=10, steps=500):
    """用 20 个样本过拟合；double_softmax=True 时先 softmax 再交给 cross_entropy（内部再做 log_softmax）。"""
    torch.manual_seed(0)
    x, y = torch.randn(20, 32), torch.randint(classes, (20,))
    model = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, classes))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(steps):
        out = model(x)
        loss = F.cross_entropy(out.softmax(-1) if double_softmax else out, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    acc = (model(x).argmax(-1) == y).float().mean().item()
    return loss.item(), acc


def teacher_data(n_train=1000, n_val=4000, d=20, classes=4, seed=0):
    """线性教师加偏置产生不平衡的 4 类标签；验证集取大一些以压低评估噪声。"""
    g = torch.Generator().manual_seed(seed)
    w, b = torch.randn(d, classes, generator=g), torch.tensor([1.5, 0.5, 0.0, -1.0])
    x = torch.randn(n_train + n_val, d, generator=g)
    y = (x @ w + 2 * b).argmax(-1)
    return x[:n_train], y[:n_train], x[n_train:], y[n_train:]


def negative_control(mode, steps=1500):
    """mode ∈ real / zero_input / shuffled_labels：同一网络、同一训练预算，只改输入或标签。"""
    xtr, ytr, xva, yva = teacher_data()
    if mode == "zero_input":
        xtr, xva = torch.zeros_like(xtr), torch.zeros_like(xva)
    if mode == "shuffled_labels":
        ytr = ytr[torch.randperm(len(ytr), generator=torch.Generator().manual_seed(1))]
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 4))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    fit_step = None
    for step in range(steps):
        out = model(xtr)
        loss = F.cross_entropy(out, ytr)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if fit_step is None and bool((out.argmax(-1) == ytr).all()):
            fit_step = step
    with torch.no_grad():
        train_acc = (model(xtr).argmax(-1) == ytr).float().mean().item()
        val_out = model(xva)
        val_loss = F.cross_entropy(val_out, yva).item()
        val_acc = (val_out.argmax(-1) == yva).float().mean().item()
    return train_acc, val_acc, val_loss, fit_step


def prior_baseline():
    """不训练也能算出的零输入基线：只学到训练集先验 π 时，验证损失 = −Σ q_k ln π_k，准确率 = 验证集里多数类的比例。"""
    _, ytr, _, yva = teacher_data()
    prior = torch.bincount(ytr, minlength=4).double() / len(ytr)
    q = torch.bincount(yva, minlength=4).double() / len(yva)
    entropy = -(prior * prior.log()).sum().item()
    return -(q * prior.log()).sum().item(), q[prior.argmax()].item(), entropy


def build_run(seed=0):
    """一次训练的全部可变状态：模型（含 dropout）、AdamW、warmup 调度器、数据采样器与读取进度。"""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 4))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50))
    data_gen = torch.Generator().manual_seed(seed + 100)
    return {"model": model, "opt": opt, "sched": sched, "gen": data_gen, "perm": None, "pos": 0}


def train_steps(run, steps, data):
    """按 run 里的状态继续训练 steps 步：取批、前向、反传、优化器与调度器各走一步。"""
    x, y = data
    for _ in range(steps):
        # 每个 epoch 用独立 Generator 打乱一次；pos 记录本 epoch 已读到哪里。
        if run["perm"] is None or run["pos"] >= len(x):
            run["perm"], run["pos"] = torch.randperm(len(x), generator=run["gen"]), 0
        idx = run["perm"][run["pos"]:run["pos"] + 32]
        run["pos"] += 32
        loss = F.cross_entropy(run["model"](x[idx]), y[idx])
        run["opt"].zero_grad()
        loss.backward()
        run["opt"].step()
        run["sched"].step()


def save_checkpoint(run):
    """把恢复训练所需的全部状态写进一个字节串（模拟磁盘上的 checkpoint 文件）。"""
    state = {"model": run["model"].state_dict(), "opt": run["opt"].state_dict(),
             "sched": run["sched"].state_dict(), "torch_rng": torch.get_rng_state(),
             "data": (run["gen"].get_state(), run["perm"], run["pos"])}
    buffer = io.BytesIO()
    torch.save(state, buffer)
    return buffer.getvalue()


def resume(blob, skip=(), seed=0):
    """模拟新进程：重新播种、重建对象，再按清单恢复；skip 里的项保持新建时的状态。"""
    run = build_run(seed)
    state = torch.load(io.BytesIO(blob), weights_only=False)
    run["model"].load_state_dict(state["model"])
    if "opt" not in skip:
        run["opt"].load_state_dict(state["opt"])
    if "sched" not in skip:
        run["sched"].load_state_dict(state["sched"])
    if "torch_rng" not in skip:
        torch.set_rng_state(state["torch_rng"])
    if "data" not in skip:
        gen_state, run["perm"], run["pos"] = state["data"]
        run["gen"].set_state(gen_state)
    return run


def resume_gaps(total=200, stop=120):
    """不中断地训练 total 步作参照；在 stop 步保存、恢复后续训；逐项漏存，比较最终权重。"""
    g = torch.Generator().manual_seed(7)
    data = torch.randn(512, 16, generator=g), torch.randint(4, (512,), generator=g)
    straight = build_run()
    train_steps(straight, total, data)
    rerun = build_run()
    train_steps(rerun, total, data)
    reference = [p.detach().clone() for p in straight["model"].parameters()]
    rerun_equal = all(torch.equal(a, b) for a, b in zip(reference, rerun["model"].parameters()))
    first = build_run()
    train_steps(first, stop, data)
    blob = save_checkpoint(first)
    gaps = {}
    for skip in [(), ("opt",), ("sched",), ("torch_rng",), ("data",)]:
        run = resume(blob, skip)
        train_steps(run, total - stop, data)
        gaps[skip[0] if skip else "full"] = max((a - b).abs().max().item()
                                               for a, b in zip(reference, run["model"].parameters()))
    return rerun_equal, gaps


def seed_run(seed, lr=1e-2, steps=200):
    """一次只差 seed 的训练：seed 同时决定初始化与数据顺序；返回固定验证集上的错误率（%）。"""
    xtr, ytr, xva, yva = seed_data()
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 5))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        idx = torch.randint(len(xtr), (64,))
        loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return 100 * (model(xva).argmax(-1) != yva).float().mean().item()


def seed_data():
    """tanh 教师网络生成 5 类标签：2000 训练、5000 验证；所有种子共用同一份数据。"""
    g = torch.Generator().manual_seed(0)
    w1, w2 = torch.randn(20, 64, generator=g), torch.randn(64, 5, generator=g)
    x = torch.randn(7000, 20, generator=g)
    y = (torch.tanh(x @ w1) @ w2).argmax(-1)
    return x[:2000], y[:2000], x[2000:], y[2000:]


def paired_t(a, b):
    """成对差 d_s = b_s − a_s 的均值、标准差与 t 统计量，自由度 k−1。"""
    d = [bi - ai for ai, bi in zip(a, b)]
    return statistics.mean(d), statistics.stdev(d), statistics.mean(d) / (statistics.stdev(d) / math.sqrt(len(d)))


def welch_t(a, b):
    """不配对的 Welch t：(mean_b − mean_a) / sqrt(s_a²/k_a + s_b²/k_b)。"""
    return (statistics.mean(b) - statistics.mean(a)) / math.sqrt(
        statistics.variance(a) / len(a) + statistics.variance(b) / len(b))


def expected_range(n):
    """n 个独立标准正态样本的期望极差 E[max − min] = ∫ 1 − Φ(x)ⁿ − (1 − Φ(x))ⁿ dx，梯形积分。"""
    x = torch.linspace(-8, 8, 16001, dtype=torch.float64)
    phi = torch.special.ndtr(x)
    return torch.trapezoid(1 - phi ** n - (1 - phi) ** n, x).item()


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


def report_hooks():
    runs = [hook_audit(False), hook_audit(True), hook_audit(True, early_stop=False)]
    calls = [r[0] for r in runs]
    # 3 个 Linear：普通前向触发 3 次；检查点重算前两个 Linear 后提前停止，共 5 次；关掉提前停止重算全部，共 6 次。
    assert calls == [3, 5, 6] and all(r[1] for r in runs) and all(r[2] == 0 for r in runs)
    print(f"[hook] 3 个 Linear 的前向 hook 触发次数：普通前向 {calls[0]}，非重入激活检查点 {calls[1]}，"
          f"关掉提前停止后 {calls[2]}；backward hook 的输出梯度与解析值一致 True；拆钩后残留 0 个")


def report_gradcheck():
    results = {bug: rmsnorm_checks(bug) for bug in (None, "drop_term", "save_r")}
    # gradgradcheck 只核对“反向函数自身的导数”，漏项的反向自洽，所以它照样通过；两项检查互不替代。
    assert results == {None: (True, True), "drop_term": (False, True), "save_r": (True, False)}
    names = {None: "正确", "drop_term": "漏掉 r 对 x 的项", "save_r": "保存中间量 r"}
    print("[gradcheck] float64 RMSNorm " + "；".join(
        f"{names[b]}：gradcheck {r[0]} gradgradcheck {r[1]}" for b, r in results.items()))
    good_gap, scale = jacobian_gap(None)
    bad_gap, _ = jacobian_gap("drop_term")
    assert good_gap < 1e-8 and bad_gap > 1e-2
    print(f"[gradcheck] 对 x 的 Jacobian 最大绝对差：正确 {good_gap:.1e}，漏项 {bad_gap:.3f}"
          f"（Jacobian 元素最大绝对值 {scale:.3f}；默认判据 atol 1e-5 + rtol 1e-3·|J|）")
    torch.manual_seed(0)
    x32 = torch.randn(4, 8, requires_grad=True)
    w32 = torch.randn(8, requires_grad=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ok32 = gradcheck(lambda x, w: RMSNormFn.apply(x, w, None), (x32, w32), raise_exception=False)
    double_warn = any("double precision" in str(m.message) for m in caught)
    assert not ok32 and double_warn
    print(f"[gradcheck] 正确实现换成 float32、默认 eps=1e-6：gradcheck {ok32}，并警告输入不是双精度 {double_warn}")


def report_fd_curve():
    hs = [10.0 ** -k for k in range(1, 11)]
    curves = {dt: fd_error_curve(dt, hs) for dt in (torch.float64, torch.float32)}
    for dt, errs in curves.items():
        print(f"[有限差分] {str(dt)[6:]} 相对误差 " + " ".join(f"h=1e-{k}:{e:.1e}" for k, e in enumerate(errs, 1)))
    # 截断误差 ∝ h²、舍入误差 ∝ ε/h，最优 h 在 ε^(1/3) 量级：float64 约 6e-6，float32 约 5e-3。
    best = {dt: hs[min(range(len(hs)), key=errs.__getitem__)] for dt, errs in curves.items()}
    eps_third = {dt: torch.finfo(dt).eps ** (1 / 3) for dt in curves}
    assert all(0.01 < best[dt] / eps_third[dt] < 100 for dt in curves)
    print(f"[有限差分] 误差最小的 h：float64 {best[torch.float64]:.0e}（ε^(1/3)={eps_third[torch.float64]:.1e}），"
          f"float32 {best[torch.float32]:.0e}（ε^(1/3)={eps_third[torch.float32]:.1e}）")


def report_silent_rmsnorm_bug():
    good_first, good_last, good_grad = train_with_rmsnorm(None)
    bad_first, bad_last, bad_grad = train_with_rmsnorm("drop_term")
    cosine = F.cosine_similarity(good_grad, bad_grad, dim=0).item()
    # 漏掉的只是每行沿 x 方向的分量（d=32 时约占 1/32 的能量），漏项梯度与正确梯度几乎同向，损失照样下降。
    assert good_first == bad_first and good_last < 0.5 * good_first and bad_last < 0.5 * bad_first
    assert 0.9 < cosine < 0.999
    print(f"[gradcheck] 同一网络训练 300 步：正确反向 {good_first:.3f} → {good_last:.3f}，"
          f"漏项反向 {bad_first:.3f} → {bad_last:.3f}；第一步 lin1 两种梯度的余弦 {cosine:.3f}（损失照样下降，只有 gradcheck 报错）")


def report_unit_tests():
    bugs = (None, "plain_list", "detach", "late_head", "zero_mask")
    rows = {bug: unit_tests(bug) for bug in bugs}
    names = {None: "正确", "plain_list": "Python list 存子层", "detach": "第二层后 detach",
             "late_head": "建优化器后换头", "zero_mask": "掩码误建成全零"}
    for bug, (unregistered, no_grad, unchanged, first, last) in rows.items():
        print(f"[单元测试] {names[bug]}：图中未注册叶子 {unregistered}；零梯度参数 {len(no_grad)}；"
              f"一步后未变参数 {len(unchanged)}{' ' + ','.join(unchanged) if unchanged else ''}；"
              f"50 步损失 {first:.3f} → {last:.3f}")
    layer01 = ["layers.0.weight", "layers.0.bias", "layers.1.weight", "layers.1.bias"]
    assert rows[None][:3] == (0, [], [])
    # 注册测试只抓 list；梯度测试抓 detach 与全零掩码；单步变化测试抓 detach 与换头，
    # 却漏掉全零掩码：AdamW 的解耦权重衰减让零梯度参数也动了。
    assert rows["plain_list"][:3] == (6, [], [])
    assert rows["detach"][:3] == (0, layer01, layer01)
    assert rows["late_head"][:3] == (0, [], ["head.weight", "head.bias"])
    assert rows["zero_mask"][0] == 0 and rows["zero_mask"][1] == layer01 + ["layers.2.weight"]
    assert rows["zero_mask"][2] == []
    # 损失全都在降，“损失下降”这条断言一个 bug 也抓不到。
    assert all(last < first for *_, first, last in rows.values())


def report_overfit():
    healthy, healthy_acc = overfit_tiny_batch(False)
    stuck, stuck_acc = overfit_tiny_batch(True)
    floor = math.log(math.e + 9) - 1
    assert healthy < 1e-3 and healthy_acc == 1.0 and stuck_acc == 1.0 and abs(stuck - floor) < 0.01
    print(f"[过拟合小批次] 20 个样本 10 类：正常 loss {healthy:.1e} acc {healthy_acc:.2f}；"
          f"softmax 后再 cross_entropy loss {stuck:.4f} acc {stuck_acc:.2f}（下界 ln(e+9)−1 = {floor:.4f}）")


def report_negative_controls():
    baseline_loss, baseline_acc, entropy = prior_baseline()
    rows = {mode: negative_control(mode) for mode in ("real", "zero_input", "shuffled_labels")}
    names = {"real": "真实输入", "zero_input": "输入置零", "shuffled_labels": "打乱训练标签"}
    for mode, (tr, va, vl, fit) in rows.items():
        fit_text = f"第 {fit} 步训练集全对" if fit is not None else "未全对"
        print(f"[负对照] {names[mode]:<6} 训练 acc {tr:.3f}  验证 acc {va:.3f}  验证 loss {vl:.3f}  {fit_text}")
    print(f"[负对照] 只学先验的理论值：验证 loss {baseline_loss:.3f}，验证 acc {baseline_acc:.3f}；训练标签熵 H(Y) {entropy:.3f}")
    real, zero, shuffled = rows["real"], rows["zero_input"], rows["shuffled_labels"]
    # 零输入只能学到先验，读数应落在不训练就能算出的理论值上。
    assert abs(zero[2] - baseline_loss) < 0.01 and abs(zero[1] - baseline_acc) < 1e-6
    # 打乱标签照样把训练集记住，但验证 loss 比只学先验还差：自信地错。
    assert shuffled[0] == 1.0 and shuffled[2] > zero[2] and real[2] < 0.5 * zero[2]
    assert shuffled[3] > real[3]


def report_resume():
    rerun_equal, gaps = resume_gaps()
    names = {"full": "完整恢复", "opt": "漏存优化器", "sched": "漏存调度器",
             "torch_rng": "漏存全局 RNG（dropout）", "data": "漏存数据进度"}
    assert rerun_equal and gaps["full"] == 0.0 and all(v > 1e-4 for k, v in gaps.items() if k != "full")
    print(f"[续训一致性] 同种子重跑逐位相同 {rerun_equal}；第 120 步保存、续训到 200 步，与不中断训练的最大权重差："
          + "；".join(f"{names[k]} {v:.2e}" for k, v in gaps.items()))


def report_seeds(k=10):
    base = [seed_run(s) for s in range(k)]
    twin = [seed_run(s + 100) for s in range(k)]
    tuned = [seed_run(s, lr=9e-3) for s in range(k)]
    mean, std = statistics.mean(base), statistics.stdev(base)
    print(f"[多种子] 基线 lr=1e-2 共 {k} 个种子，错误率 % 均值 {mean:.2f} 标准差 {std:.2f} 最小 {min(base):.2f} 最大 {max(base):.2f}；"
          f"极差 {(max(base) - min(base)) / std:.2f}σ（正态 n={k} 的期望极差 {expected_range(k):.3f}σ）")
    # Henderson 等把相同超参的 10 次试验分成两组各 5 次；这里枚举全部 C(10,5)/2 = 126 种分法（种子 0 固定在第一组）。
    splits = []
    for rest in itertools.combinations(range(1, k), k // 2 - 1):
        first = [base[0]] + [base[i] for i in rest]
        second = [base[i] for i in range(1, k) if i not in rest]
        splits.append(abs(welch_t(first, second)))
    halves = sorted(base)
    worst = abs(welch_t(halves[:k // 2], halves[k // 2:]))
    hits = sum(t > 2.306 for t in splits)
    print(f"[多种子] 同一配置的 10 次任意分成两组各 5 次：{len(splits)} 种分法中 {hits} 种 |t|>2.306（df=8，p<0.05），"
          f"占 {hits / len(splits):.3f}；最极端的分法即按好坏分，{statistics.mean(halves[:5]):.2f} 对 "
          f"{statistics.mean(halves[5:]):.2f}，|t| = {worst:.2f}")
    aa = welch_t(base, twin)
    print(f"[多种子] A/A：同一配置换种子 100–109，均值 {statistics.mean(twin):.2f}，差 {statistics.mean(twin) - mean:+.2f}，"
          f"Welch t = {aa:+.2f}")
    d_mean, d_std, t = paired_t(base, tuned)
    ab = welch_t(base, tuned)
    sigma_diff = math.sqrt(statistics.variance(base) + statistics.variance(tuned))
    # 不同种子的 90 对（去掉同种子的 10 对），模拟“各跑一次就比较”。
    cross = sum(tuned[j] < base[i] for i in range(k) for j in range(k) if i != j) / (k * (k - 1))
    theory = torch.special.ndtr(torch.tensor(-d_mean / sigma_diff, dtype=torch.float64)).item()
    print(f"[多种子] A/B：lr 1e-2→9e-3，均值 {statistics.mean(tuned):.2f}；不配对 Welch t = {ab:+.2f}；"
          f"同种子配对差 {d_mean:+.2f} ± {d_std:.2f}（不配对时差的标准差 {sigma_diff:.2f}），配对 t = {t:+.2f}"
          f"（df={k - 1}，|t|>2.262 为 p<0.05）")
    print(f"[多种子] 任取一对不同种子单次比较，9e-3 胜出的比例 {cross:.2f}（正态近似 Φ(Δ/√(σA²+σB²)) = {theory:.2f}）")
    print("[多种子] 逐种子错误率 %（种子 0–9）：lr=1e-2 " + " ".join(f"{v:.2f}" for v in base)
          + "；lr=9e-3 " + " ".join(f"{v:.2f}" for v in tuned))
    # A/A 与 A/B 的均值差同量级，不配对都不显著；同种子配对消掉了初始化与数据顺序的方差，才分得出来。
    assert abs(aa) < 2.101 and abs(ab) < 2.101 and abs(t) > 2.262 and d_mean < 0
    assert d_std < 0.5 * sigma_diff and abs(cross - theory) < 0.05
    # 任意分组的“显著”比例接近名义的 5%；按好坏分组是全部分法里差距最大的一种，差距由排序制造。
    assert hits / len(splits) < 0.1 and abs(worst - max(splits)) < 1e-9


def main() -> None:
    report_initial_loss()
    report_dependency()
    report_hooks()
    report_gradcheck()
    report_fd_curve()
    report_silent_rmsnorm_bug()
    report_unit_tests()
    report_overfit()
    report_negative_controls()
    report_resume()
    report_seeds()


if __name__ == "__main__":
    main()
