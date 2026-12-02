"""单机 CPU 训练：核对线程池设置、DataLoader worker 的线程与种子、CPU 上 BF16 autocast 的算子精度。"""

import os
import subprocess
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info


def run_fresh_python(code, **env):
    # 线程池只能在进程启动早期设定，所以在新解释器里检查。
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def thread_settings():
    # OMP_NUM_THREADS 在线程池首次使用时决定 intra-op 线程数。
    intra = run_fresh_python("import torch; print(torch.get_num_threads())", OMP_NUM_THREADS="3")
    assert intra == "3", intra
    # inter-op 线程池只能设一次，且必须在任何 inter-op 并行工作开始之前。
    second_call = run_fresh_python(
        "import torch\n"
        "torch.set_num_interop_threads(2)\n"
        "try:\n"
        "    torch.set_num_interop_threads(4)\n"
        "    print('accepted')\n"
        "except RuntimeError:\n"
        "    print('rejected', torch.get_num_interop_threads())\n"
    )
    assert second_call == "rejected 2", second_call
    return int(intra)


def same_update_any_threads(thread_counts=(1, 2, 4)):
    # 同一次 SGD 更新分别用 1、2、4 个 intra-op 线程计算。
    results, totals = [], []
    values = torch.randn(1_000_000, generator=torch.Generator().manual_seed(1))
    for count in thread_counts:
        torch.set_num_threads(count)
        totals.append(values.sum().item())  # 一百万个数的求和按线程分块
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        x = torch.randn(512, 64)
        y = torch.randn(512, 1)
        loss = F.mse_loss(model(x), y, reduction="sum") / len(x)
        loss.backward()
        optimizer.step()
        results.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
    # 线程数改变求和的分块顺序：只保证舍入误差内一致，不保证逐位相同。
    for other in results[1:]:
        torch.testing.assert_close(other, results[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(torch.tensor(totals), torch.full((len(totals),), totals[0]), rtol=1e-6, atol=1e-3)
    max_diff = max((other - results[0]).abs().max().item() for other in results[1:])
    torch.set_num_threads(1)
    return max_diff, len(set(totals))


class WorkerProbe(Dataset):
    """每取一个样本，就报告处理它的 worker、该进程的线程数和种子，再抽一个增强随机数。"""

    def __len__(self):
        return 6

    def __getitem__(self, index):
        info = get_worker_info()
        noise = torch.rand(()).item()  # 模拟随机数据增强
        return index, torch.get_num_threads(), info.id, info.seed, torch.initial_seed(), noise


def load_probe(num_workers, seed=7):
    # batch_size=None 关闭自动拼批，worker 直接返回 Python 数值。
    loader = DataLoader(
        WorkerProbe(),
        batch_size=None,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
    )
    return list(loader)


def worker_seeds_and_threads():
    rows = load_probe(num_workers=2)
    # 主进程用 loader 的 generator 抽一个 int64 作为 base_seed。
    base_seed = torch.empty((), dtype=torch.int64).random_(generator=torch.Generator().manual_seed(7)).item()
    for index, threads, worker_id, seed, initial_seed, _ in rows:
        assert threads == 1, (index, threads)  # worker 进程启动时被设为 1 个 intra-op 线程
        assert seed == initial_seed == base_seed + worker_id, (index, seed, base_seed)
    assert [row[0] for row in rows] == list(range(6))  # 产出顺序仍按采样顺序
    # 同一 generator、同一 worker 数：增强随机数可以复现。
    assert load_probe(num_workers=2) == rows
    # 改 worker 数，样本落到别的 worker、别的随机流上，增强随机数随之改变。
    noise_two = [row[-1] for row in rows]
    noise_three = [row[-1] for row in load_probe(num_workers=3)]
    assert noise_two[0] == noise_three[0] and noise_two != noise_three
    return [row[2] for row in rows]


class TokenStream(IterableDataset):
    """流式数据：每个 worker 都会拿到整个数据集对象的一份副本。"""

    def __init__(self, shard):
        self.shard = shard

    def __iter__(self):
        indices = range(6)
        info = get_worker_info()
        if self.shard and info is not None:
            indices = indices[info.id :: info.num_workers]
        return iter(indices)


def iterable_sharding():
    duplicated = sorted(DataLoader(TokenStream(shard=False), batch_size=None, num_workers=2))
    sharded = sorted(DataLoader(TokenStream(shard=True), batch_size=None, num_workers=2))
    assert duplicated == sorted(list(range(6)) * 2)  # 不切分时，每条记录被读两遍
    assert sharded == list(range(6))  # 按 worker id 切分后，每条恰好一遍
    return len(duplicated), len(sharded)


def cpu_autocast_dtypes():
    torch.manual_seed(0)
    x = torch.randn(32, 16)
    target = torch.randint(0, 8, (32,))
    linear = torch.nn.Linear(16, 8)
    norm = torch.nn.LayerNorm(8)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits = linear(x)
        normed = norm(logits)
        probs = F.softmax(normed, dim=-1)
        loss = F.cross_entropy(normed, target)
    dtypes = {"linear": logits.dtype, "layer_norm": normed.dtype, "softmax": probs.dtype, "cross_entropy": loss.dtype}
    # CPU 表：linear 转 BF16；layer_norm、softmax 不在表中，沿用上游 BF16；cross_entropy 转回 FP32。
    assert dtypes == {
        "linear": torch.bfloat16,
        "layer_norm": torch.bfloat16,
        "softmax": torch.bfloat16,
        "cross_entropy": torch.float32,
    }, dtypes
    loss.backward()  # 反向放在 autocast 之外
    assert linear.weight.dtype == linear.weight.grad.dtype == torch.float32
    bf16_grad = linear.weight.grad.clone()

    linear.weight.grad = None
    norm.zero_grad(set_to_none=True)
    F.cross_entropy(norm(linear(x)), target).backward()
    relative = ((bf16_grad - linear.weight.grad).norm() / linear.weight.grad.norm()).item()
    assert relative < 5e-2, relative  # BF16 只有 8 位有效位，梯度与 FP32 相差在百分之几以内

    # BF16 的指数位与 FP32 相同，1e-8 不会像 FP16 那样下溢为 0，所以不需要 GradScaler。
    assert torch.tensor(1e-8).to(torch.bfloat16).item() > 0
    assert torch.tensor(1e-8).to(torch.float16).item() == 0
    return relative


def channels_last_conv():
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(3, 8, kernel_size=3)
    image = torch.randn(2, 3, 16, 16)
    nhwc = image.to(memory_format=torch.channels_last)
    # 形状不变，变的只是步长：通道成了最内层维度。
    assert image.shape == nhwc.shape and nhwc.stride() == (768, 1, 48, 3)
    out = conv(nhwc)
    assert out.is_contiguous(memory_format=torch.channels_last)  # 卷积输出沿用 channels_last
    torch.testing.assert_close(out, conv(image), rtol=1e-5, atol=1e-5)


BENCH_CODE = """
import sys, time, torch
torch.set_num_threads(int(sys.argv[1]))
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.ReLU(), torch.nn.Linear(1024, 1024))
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
x = torch.randn(256, 1024)
for _ in range(3):
    model(x).square().mean().backward()
start = time.perf_counter()
for _ in range(60):
    optimizer.zero_grad()
    model(x).square().mean().backward()
    optimizer.step()
print(time.perf_counter() - start)
"""


def oversubscription_bench(configs=((1, 8), (1, 2), (4, 8), (4, 2), (4, 1)), repeats=5):
    # 可选计时：M 个进程同时训练，每个进程 T 个 intra-op 线程。结果取决于机器，只打印、不断言。
    for processes, threads in configs:
        totals = []
        for _ in range(repeats):
            jobs = [
                subprocess.Popen([sys.executable, "-c", BENCH_CODE, str(threads)], stdout=subprocess.PIPE, text=True)
                for _ in range(processes)
            ]
            slowest = max(float(job.communicate()[0]) for job in jobs)
            totals.append(processes * 60 / slowest)
        median = sorted(totals)[len(totals) // 2]
        print(f"本机实测：{processes} 个进程 × {threads} 线程，合计 {median:.0f} 步/秒（{repeats} 次中位数）")


def main():
    if "--bench" in sys.argv:
        oversubscription_bench()
        return
    intra = thread_settings()
    max_diff, distinct_sums = same_update_any_threads()
    workers = worker_seeds_and_threads()
    duplicated, sharded = iterable_sharding()
    relative = cpu_autocast_dtypes()
    channels_last_conv()
    print(
        f"OMP_NUM_THREADS=3 给出 {intra} 个 intra-op 线程；1/2/4 线程的更新最大差 {max_diff:.1e}，"
        f"百万元素求和得到 {distinct_sums} 个不同的舍入结果；"
        f"样本依次由 worker {workers} 处理，worker 内 1 线程、种子为 base_seed+id；"
        f"流式数据不切分读 {duplicated} 条、切分后 {sharded} 条；BF16 autocast 梯度相对误差 {relative:.2%}"
    )


if __name__ == "__main__":
    main()
