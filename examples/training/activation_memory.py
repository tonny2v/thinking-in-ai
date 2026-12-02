"""在 CPU 上核对单卡显存账本：模型状态、保存的激活与激活重计算。"""

import warnings

import torch
from torch._dynamo.utils import counters
from torch.utils.checkpoint import checkpoint

S, B, H, LAYERS = 8, 2, 16, 16  # 序列长、批量、隐藏维、层数（教学设定）


def state_bytes_per_parameter(recipe):
    # 每个参数常驻的模型状态，单位字节（ZeRO §3.1 的口径）。
    if recipe == "mixed_adam":  # FP16/BF16 权重与梯度 + FP32 主权重、一阶矩、二阶矩
        return {"权重": 2, "梯度": 2, "主权重": 4, "一阶矩": 4, "二阶矩": 4}
    if recipe == "fp32_adam":  # 全 FP32；autocast 也属于这一档，参数和状态不变
        return {"权重": 4, "梯度": 4, "一阶矩": 4, "二阶矩": 4}
    raise ValueError(recipe)


def measured_adam_state_bytes(model):
    # 真跑一步 Adam，再逐个张量量出参数、梯度和两个矩的字节数。
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model(torch.randn(S, B, H)).square().mean().backward()
    assert not optimizer.state  # 两个矩在第一次 step() 里才分配，首步峰值因此更高
    optimizer.step()
    ledger = {"权重": 0, "梯度": 0, "一阶矩": 0, "二阶矩": 0}
    for p in model.parameters():
        state = optimizer.state[p]
        ledger["权重"] += p.nbytes
        ledger["梯度"] += p.grad.nbytes
        ledger["一阶矩"] += state["exp_avg"].nbytes
        ledger["二阶矩"] += state["exp_avg_sq"].nbytes
    return ledger


def transformer_activation_bytes(s, b, h, a, layers, mode="none"):
    # Korthikanti 等 2022 式 (1)(5)(6) 与 §5：16 位激活、1 字节 dropout 掩码、无模型并行。
    if mode == "none":
        return s * b * h * layers * (34 + 5 * a * s / h)
    if mode == "selective":  # 只重算 QK^T、softmax、dropout、乘 V
        return 34 * s * b * h * layers
    if mode == "full":  # 每层只留输入
        return 2 * s * b * h * layers
    raise ValueError(mode)


class Block(torch.nn.Module):
    """y = x + dropout(W2·gelu(W1·x))，即 Korthikanti 等 §4.1 中的 MLP 子层。"""

    calls = 0

    def __init__(self, h):
        super().__init__()
        self.fc1 = torch.nn.Linear(h, 4 * h)
        self.fc2 = torch.nn.Linear(4 * h, h)
        self.dropout = torch.nn.Dropout(0.1)

    def forward(self, x):
        Block.calls += 1  # 统计前向被执行了几次
        return x + self.dropout(self.fc2(torch.nn.functional.gelu(self.fc1(x))))


class Stack(torch.nn.Module):
    def __init__(self, h, layers):
        super().__init__()
        self.blocks = torch.nn.ModuleList(Block(h) for _ in range(layers))
        self.segments = 0  # 0 表示不做检查点；k 表示把各层均分成 k 段
        self.preserve_rng = True

    def forward(self, x):
        if self.segments == 0:
            for block in self.blocks:
                x = block(x)
            return x
        size = len(self.blocks) // self.segments
        for start in range(0, len(self.blocks), size):
            run = self.blocks[start:start + size]
            # 非重入式 checkpoint 只经 save_for_backward 保存区段输入，区段内部的激活不保存。
            x = checkpoint(lambda t, run=run: _run(run, t), x,
                           use_reentrant=False, preserve_rng_state=self.preserve_rng)
        return x


def _run(blocks, x):
    for block in blocks:
        x = block(x)
    return x


def saved_activation_bytes(model, x):
    # 前向期间 autograd 每保存一个张量，pack 钩子就被调用一次；按存储去重，排除参数。
    # checkpoint 的区段输入也经 save_for_backward 保存，同样会被这里统计到。
    parameter_storages = {p.untyped_storage().data_ptr() for p in model.parameters()}
    seen = {}

    def pack(t):
        ptr = t.untyped_storage().data_ptr()
        if ptr not in parameter_storages:
            seen[ptr] = t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = model(x)
    return out, sum(seen.values())


def checkpoint_gradients(model, x, segments, preserve_rng=True):
    # 同一随机种子下做一次前向和反向，返回梯度、前向调用次数和保存的激活字节数。
    model.segments, model.preserve_rng = segments, preserve_rng
    model.zero_grad(set_to_none=True)
    Block.calls = 0
    torch.manual_seed(0)
    out, saved = saved_activation_bytes(model, x)
    out.square().mean().backward()
    return [p.grad.clone() for p in model.parameters()], Block.calls, saved


def offload_bytes_per_parameter():
    # ZeRO-Offload §3 与表 1：前反向留在 GPU，FP16 梯度和 FP32 优化器状态连同更新放到 CPU。
    gpu = {"FP16 权重": 2}
    cpu = {"FP16 梯度": 2, "FP32 主权重": 4, "一阶矩": 4, "二阶矩": 4}
    pcie_per_step = 2 + 2  # 梯度 GPU→CPU，更新后的 FP16 权重 CPU→GPU
    return gpu, cpu, pcie_per_step


def branchy(t):
    t = t * 2
    if t.sum() > 0:  # 分支取决于张量的值，Dynamo 无法在编译期确定
        return t + 1
    return t - 1


def compile_check(model, x):
    # 依赖数据的 if 让 Dynamo 断图：前半段一张图，按分支结果续跑后半段，另一张图。
    explained = torch._dynamo.explain(branchy)(x)
    breaks = (explained.graph_break_count, explained.graph_count)
    model.eval()
    model.segments = 0

    def clean(t):  # 与 model 共用参数，但不含 Block.calls += 1 这类 Python 副作用
        for blk in model.blocks:
            t = t + blk.dropout(blk.fc2(torch.nn.functional.gelu(blk.fc1(t))))
        return t

    try:  # TorchInductor 的 CPU 后端要调用本机 C++ 编译器；没有时跳过
        torch._dynamo.reset()
        counters.clear()
        compiled = torch.compile(clean, dynamic=False)
        with torch.no_grad():
            torch.testing.assert_close(compiled(x), model(x), rtol=1e-5, atol=1e-5)
            assert counters["stats"]["unique_graphs"] == 1  # 整个前向是一张图
            longer = torch.randn(2 * x.shape[0], *x.shape[1:])
            torch.testing.assert_close(compiled(longer), model(longer), rtol=1e-5, atol=1e-5)
            assert counters["stats"]["unique_graphs"] == 2  # 序列长 8→16，形状守卫失败，重编译
        return breaks, "与 eager 一致，换序列长后重编译 1 次"
    except AssertionError:
        raise  # 数值或重编译次数不符必须报错，不能当作环境问题跳过
    except Exception as error:  # noqa: BLE001
        return breaks, f"跳过（{type(error).__name__}）"


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(114)
    model = Stack(H, LAYERS)
    psi = sum(p.numel() for p in model.parameters())

    # 1. 模型状态账本：公式与实测张量字节数一致。
    assert sum(state_bytes_per_parameter("mixed_adam").values()) == 16
    assert sum(state_bytes_per_parameter("fp32_adam").values()) == 16
    assert 16 * 1.5e9 / 1e9 == 24  # ZeRO §3.1：1.5B 参数的 GPT-2 至少 24 GB
    ledger = measured_adam_state_bytes(Stack(H, LAYERS))
    assert ledger == {k: v * psi for k, v in state_bytes_per_parameter("fp32_adam").items()}
    gpu, cpu, pcie = offload_bytes_per_parameter()
    assert sum(gpu.values()) + sum(cpu.values()) == 16 and 16 // sum(gpu.values()) == 8 and pcie == 4

    # 2. 激活公式：GPT-3 的 5as/h = 80，选择性重算省约 70%（Korthikanti 等 §5）。
    full = transformer_activation_bytes(2048, 1, 12288, 96, 1)
    selective = transformer_activation_bytes(2048, 1, 12288, 96, 1, "selective")
    assert round(1 - selective / full, 2) == 0.70
    assert transformer_activation_bytes(2048, 1, 12288, 96, 1, "full") / full == 2 / 114  # 全层重算只留输入

    # 3. 实测保存的激活：每层存 fc1 输入 h、gelu 输入 4h、fc2 输入 4h 三个 FP32 张量，
    #    再加 h 个 dropout 掩码。CPU 走非融合 dropout，掩码是 FP32 噪声张量，共 (4+16+16+4)·sbh 字节；
    #    CUDA 的融合核存 1 字节布尔掩码，为 37·sbh，即 Korthikanti 的 MLP 项 19·sbh 换成 FP32。
    #    全层检查点只留每层输入 4·sbh。
    x = torch.randn(S, B, H, requires_grad=True)
    model.train()
    base_grads, base_calls, base_bytes = checkpoint_gradients(model, x, segments=0)
    assert base_calls == LAYERS and base_bytes == 40 * S * B * H * LAYERS
    grads, calls, held = checkpoint_gradients(model, x, segments=LAYERS)
    assert calls == 2 * LAYERS and held == 4 * S * B * H * LAYERS
    for g, ref in zip(grads, base_grads):
        torch.testing.assert_close(g, ref, rtol=0, atol=0)  # 逐位相同

    # 3b. CPU 上用 BF16 autocast：保存的激活减半为 20·sbh，但每个矩阵乘的权重多存一份 2 B 的低精度副本。
    model.segments = 0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, amp_bytes = saved_activation_bytes(model, x)
    matmul_weights = sum(blk.fc1.weight.numel() + blk.fc2.weight.numel() for blk in model.blocks)
    assert amp_bytes == 20 * S * B * H * LAYERS + 2 * matmul_weights

    # 4. 分 k 段时，前向后常驻 k 个区段输入（实测），反向重算一段时再加 L/k 层激活（Chen 等式 (1) 的估算）。
    #    每层激活 m 与区段输入 c 之比 r = m/c，峰值 k·c + (L/k)·m 在 k* = √(rL) 处最小；
    #    r = 1 时就是 Chen 的 √L。这里 r = 10，k* ≈ 12.6，候选里每层单独一段最省。
    per_layer, boundary = base_bytes // LAYERS, 4 * S * B * H
    peaks = {}
    for k in (1, 2, 4, 8, 16):
        _, calls, held = checkpoint_gradients(model, x, segments=k)
        assert calls == 2 * LAYERS and held == k * boundary
        peaks[k] = held + (LAYERS // k) * per_layer
    k_star = (per_layer / boundary * LAYERS) ** 0.5
    assert per_layer == 10 * boundary and min(peaks, key=peaks.get) == 16 and 12 < k_star < 13

    # 5. 不保存随机状态时，重算抽到另一组 dropout 掩码，梯度就变了。
    bad_grads, _, _ = checkpoint_gradients(model, x, segments=LAYERS, preserve_rng=False)
    assert any(not torch.equal(g, ref) for g, ref in zip(bad_grads, base_grads))

    # 6. 2.9.1 中不写 use_reentrant 只告警并退回 True；重入式要求输入带梯度，否则参数拿不到梯度。
    #    后面还有不做检查点的层时，反向不报错，被包住的层却静默地没有梯度。
    probe, head = Block(H), torch.nn.Linear(H, 1)
    data = torch.randn(S, B, H)  # 原始输入，不带梯度
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        head(checkpoint(probe, data)).sum().backward()
    assert any("use_reentrant" in str(w.message) for w in caught)
    assert probe.fc1.weight.grad is None and head.weight.grad is not None
    head(checkpoint(probe, data, use_reentrant=False)).sum().backward()
    assert probe.fc1.weight.grad is not None

    # 7. torch.compile：依赖数据的分支造成图中断；编译结果与 eager 一致；换形状触发重编译。
    breaks, compiled_note = compile_check(model, x.detach())
    assert breaks == (1, 2)

    print(f"参数 {psi}；FP32 Adam 实测 {sum(ledger.values())} B = 16 B/参数；"
          f"保存激活 {base_bytes} B → 全层检查点 {LAYERS * 4 * S * B * H} B，前向 {LAYERS}→{2 * LAYERS} 次，梯度逐位相同；BF16 autocast 保存 {amp_bytes} B（含权重副本 {2 * matmul_weights} B）；"
          f"分段峰值估算 {peaks}，k*≈{k_star:.1f}；依赖数据的分支断图 1 处、得到 2 张图；torch.compile {compiled_note}")


if __name__ == "__main__":
    main()
