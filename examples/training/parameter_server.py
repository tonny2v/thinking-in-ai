"""参数服务器的两个机制：按 key 分片的稀疏 pull/push，以及 BSP、SSP、ASP 三种一致性。

第一部分实际启动 4 个 CPU 进程（2 个 server 分片、2 个 worker），经 torch.distributed.rpc 通信；
第二部分是单进程的确定性事件模拟，用显式的时钟和事件顺序代替网络，只用来核对一致性规则。
"""

import heapq
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Condition

import torch
import torch.distributed.rpc as rpc
import torch.multiprocessing as mp

VOCAB, DIM, SHARD_SIZE = 12, 2, 6  # 12 行 embedding，按 key 区间分到 2 个 server
SERVERS, WORKERS = ["server0", "server1"], ["worker0", "worker1"]
STEPS, LR, EXAMPLES = 4, 0.5, 3  # 每个 worker 每步 3 条样本，每条含 2 个 id

# server 进程里的全局状态：本分片的行、每个 worker 已提交的时钟、pull 日志。
TABLE, OFFSET, COMMITTED, PULL_LOG, GATE = None, 0, {}, [], Condition()


def make_batch(worker, step):
    """确定性地生成一批样本。worker 0 的 id 取 0..9，worker 1 只取 0..5（只落在 server0）；
    第 10、11 行永远不会出现。"""
    generator = torch.Generator().manual_seed(100 * worker + step)
    ids = torch.randint(0, 10 if worker == 0 else 6, (EXAMPLES, 2), generator=generator)
    target = torch.randn(EXAMPLES, DIM, generator=generator)
    return ids, target


def initial_table():
    return torch.arange(VOCAB * DIM, dtype=torch.float32).reshape(VOCAB, DIM) / 10


def server_pull(ids, worker, clock, staleness):
    # 有界陈旧度：所有 worker 都提交到 clock - staleness 之前，读请求一直等待。staleness=0 即 BSP。
    with GATE:
        assert GATE.wait_for(lambda: min(COMMITTED.values()) >= clock - staleness, timeout=10)
        PULL_LOG.append((worker, clock, ids.tolist()))
        return TABLE[ids - OFFSET].clone()


def server_push(ids, grads, worker, clock):
    # 空 push 也要发：它不带任何行，只把该 worker 在本分片上的时钟推进到 clock + 1。
    with GATE:
        TABLE.index_add_(0, ids - OFFSET, grads, alpha=-LR)
        COMMITTED[worker] = clock + 1
        GATE.notify_all()


def server_log():
    return PULL_LOG


def worker_step(worker, clock, staleness, total_examples):
    ids, target = make_batch(worker, clock)
    batch_ids, position = torch.unique(ids, return_inverse=True)  # 只拉本批出现过的 id
    shard = batch_ids // SHARD_SIZE  # 按 key 区间找到负责的 server
    rows = torch.cat([
        rpc.rpc_sync(name, server_pull, args=(batch_ids[shard == k], worker, clock, staleness))
        for k, name in enumerate(SERVERS)
    ]).requires_grad_()
    prediction = rows[position].sum(dim=1)  # EmbeddingBag(sum)：每条样本两行相加
    # 分母取所有 worker 本步样本总数，两份梯度直接相加就等于整批均值的梯度。
    loss = (prediction - target).square().sum() / total_examples
    loss.backward()
    if worker == 1:
        time.sleep(0.02)  # 让 worker 1 成为慢节点；没有闸门时 worker 0 会读到旧参数
    for k, name in enumerate(SERVERS):
        rpc.rpc_sync(name, server_push, args=(batch_ids[shard == k], rows.grad[shard == k], worker, clock))
    return len(batch_ids)


def synchronous_sgd():
    """单进程对照：每步把两个 worker 的样本合成一批，在整张表上做 SGD。"""
    table = initial_table()
    for step in range(STEPS):
        batches = [make_batch(worker, step) for worker in range(len(WORKERS))]
        ids = torch.cat([b[0] for b in batches])
        target = torch.cat([b[1] for b in batches])
        weights = table.clone().requires_grad_()
        loss = (weights[ids].sum(dim=1) - target).square().sum() / len(ids)
        loss.backward()
        table -= LR * weights.grad
    return table


def run_node(rank, rendezvous):
    global TABLE, OFFSET, COMMITTED
    torch.set_num_threads(1)
    names = SERVERS + WORKERS
    if rank < len(SERVERS):
        OFFSET = rank * SHARD_SIZE
        TABLE = initial_table()[OFFSET:OFFSET + SHARD_SIZE].clone()
        COMMITTED = {w: 0 for w in range(len(WORKERS))}
    options = rpc.TensorPipeRpcBackendOptions(init_method=rendezvous, num_worker_threads=8, _transports=["uv"])
    rpc.init_rpc(names[rank], rank=rank, world_size=len(names), rpc_backend_options=options)
    if rank >= len(SERVERS):
        worker = rank - len(SERVERS)
        total = EXAMPLES * len(WORKERS)
        pulled = [worker_step(worker, clock, 0, total) for clock in range(STEPS)]
        assert max(pulled) <= 2 * EXAMPLES < VOCAB  # 每步最多拉 6 行，而不是整表 12 行
        if worker == 0:
            # clock=STEPS、staleness=0 的读请求会等到两个 worker 的全部 push 都落地。
            everything = torch.arange(VOCAB)
            table = torch.cat([
                rpc.rpc_sync(name, server_pull, args=(everything[k * SHARD_SIZE:(k + 1) * SHARD_SIZE], -1, STEPS, 0))
                for k, name in enumerate(SERVERS)
            ])
            torch.testing.assert_close(table, synchronous_sgd())  # BSP 的结果等于同步 SGD
            torch.testing.assert_close(table[10:], initial_table()[10:])  # 没出现过的行没被改动
            for k, name in enumerate(SERVERS):
                for w, clock, ids in rpc.rpc_sync(name, server_log):
                    if w < 0:
                        continue
                    expected = torch.unique(make_batch(w, clock)[0])
                    # 每次 pull 只带本批、且属于该分片区间的 id
                    assert ids == expected[expected // SHARD_SIZE == k].tolist()
                    assert 10 not in ids and 11 not in ids
            print(f"RPC：2 个分片、2 个 worker、{STEPS} 步 BSP；worker0 每步最多拉 {max(pulled)}/{VOCAB} 行，结果与同步 SGD 一致")
    rpc.shutdown()


# ---------- 第二部分：单进程事件模拟（教学设定），核对 BSP / SSP / ASP 的读写规则 ----------

CENTERS = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -4.0]])  # 每个 worker 的局部最优点
SPEEDS = [1, 1, 1, 6]  # worker 3 每个时钟要 6 个时间单位，是慢节点
SIM_LR, TOTAL_PUSHES = 0.1, 96


def excess_loss(w):
    # 全局目标是四个 worker 局部二次损失的平均，最优点是 CENTERS 的均值；返回高出最优值的部分。
    def loss(v):
        return 0.5 * (v - CENTERS).square().sum(dim=1).mean().item()
    return loss(w) - loss(CENTERS.mean(dim=0))


def simulate(staleness):
    """staleness=None 表示 ASP。返回最终参数、所需时间、每次读到的提交集合。"""
    workers = len(SPEEDS)
    w = torch.zeros(2)
    committed = [0] * workers  # 每个 worker 已提交的时钟数，也是它下一个时钟的编号
    history = []  # 已落地的提交 (worker, 时间戳)
    reads = []  # (读者, 时钟, 读到的提交集合)
    events, waiting, pushes = [], set(range(workers)), 0

    def try_start(now):
        for p in sorted(waiting):
            clock = committed[p]
            # SSP 闸门：最快与最慢 worker 的时钟差不超过 s；ASP 不设闸门。
            if staleness is None or clock - min(committed) <= staleness:
                waiting.discard(p)
                reads.append((p, clock, set(history)))
                heapq.heappush(events, (now + SPEEDS[p], p, clock, w.clone()))

    try_start(0)
    while pushes < TOTAL_PUSHES:
        now, p, clock, snapshot = heapq.heappop(events)
        w -= SIM_LR * (snapshot - CENTERS[p])  # 梯度在读到的旧参数上计算
        history.append((p, clock))
        committed[p] += 1
        pushes += 1
        waiting.add(p)
        try_start(now)
    return w, now, reads


def check_consistency():
    # s=0：同一时钟内所有 worker 读到同一版本，结果等于每步把四个梯度相加的同步 SGD。
    w_bsp, _, _ = simulate(0)
    w_sync = torch.zeros(2)
    for _ in range(TOTAL_PUSHES // len(SPEEDS)):
        w_sync = w_sync - SIM_LR * (w_sync - CENTERS).sum(dim=0)
    torch.testing.assert_close(w_bsp, w_sync)

    results = {}
    for s in (0, 1, 3, None):
        w, elapsed, reads = simulate(s)
        bound = 3 if s is None else s
        # Ho 等人的保证：时钟 c 的读取一定看到所有时间戳 ≤ c-s-1 的提交。
        violations = sum(
            1 for _, clock, seen in reads
            for q in range(len(SPEEDS)) for t in range(clock - bound)
            if (q, t) not in seen
        )
        results[s] = (excess_loss(w), elapsed, violations)
        if s is not None:
            assert violations == 0
    assert results[None][2] > 0  # 去掉闸门后，s=3 的保证被打破
    elapsed = [results[s][1] for s in (0, 1, 3, None)]
    assert elapsed == sorted(elapsed, reverse=True)  # s 越大，等待越少，完成同样提交数越快
    losses = [results[s][0] for s in (0, 1, 3, None)]
    # 教学设定：慢节点的数据只在它自己的梯度里，时钟差越大，它被欠采样得越多、梯度也越旧。
    assert losses == sorted(losses) and losses[3] > 10 * losses[1]
    return results


def main() -> None:
    with TemporaryDirectory() as directory:
        rendezvous = (Path(directory) / "rpc").as_uri()
        mp.spawn(run_node, args=(rendezvous,), nprocs=len(SERVERS) + len(WORKERS))
    results = check_consistency()
    summary = "；".join(
        f"{'ASP' if s is None else f's={s}'} 用时 {t}、超额损失 {loss:.4f}" for s, (loss, t, _) in results.items()
    )
    print(f"事件模拟（教学设定，{TOTAL_PUSHES} 次提交）：{summary}")


if __name__ == "__main__":
    main()
