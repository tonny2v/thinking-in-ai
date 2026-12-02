"""在两个 CPU rank 上用 Accelerate 跑一次梯度累积，核对它替你做了哪些缩放。"""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from accelerate import Accelerator

# 每个 rank 一次更新累积两个 microbatch，四个 microbatch 的条数各不相同（教学设定）。
SHARDS = {
    0: [torch.tensor([[1.0]]), torch.tensor([[2.0], [3.0]])],
    1: [torch.tensor([[2.0]]), torch.tensor([[1.0]])],
}
ACCUMULATION = 2


def one_update(accelerator, microbatches, token_weighted):
    """在同一个起点上做一次更新，返回第一个 microbatch 后与更新结束时的梯度。"""
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    # 步首求本次更新所有 microbatch、所有 rank 的有效条数。
    count = torch.tensor(float(sum(len(batch) for batch in microbatches)))
    n_valid = accelerator.reduce(count, reduction="sum")
    synced, grads = [], []
    for batch in microbatches:
        with accelerator.accumulate(model):
            squared_error = (model(batch) - 2 * batch).square()
            if token_weighted:
                # backward 会除以累积步数，DDP 会除以进程数，先把两者乘回来。
                loss = squared_error.sum() * ACCUMULATION * accelerator.num_processes / n_valid
            else:
                loss = squared_error.mean()
            accelerator.backward(loss)
            synced.append(accelerator.sync_gradients)
            grads.append(accelerator.unwrap_model(model).weight.grad.clone())
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
    return synced, grads, scheduler.scheduler.last_epoch


def rank_step(rank, rendezvous):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2", LOCAL_WORLD_SIZE="2", OMP_NUM_THREADS="1")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        accelerator = Accelerator(cpu=True, gradient_accumulation_steps=ACCUMULATION)
        assert accelerator.num_processes == 2
        microbatches = SHARDS[rank]

        synced, grads, lr_steps = one_update(accelerator, microbatches, token_weighted=False)
        # 前一个 microbatch 处在 no_sync 中，梯度只在本地：rank 0 为 -2/2，rank 1 为 -8/2。
        assert synced == [False, True]
        torch.testing.assert_close(grads[0], torch.tensor([[-1.0 if rank == 0 else -4.0]]))
        # 默认写法是“每个 microbatch 取均值，再除以累积步数，再做 rank 平均”，得到 -6.25。
        torch.testing.assert_close(grads[1], torch.tensor([[-6.25]]))
        # 一次优化器更新，学习率计划却前进了进程数那么多步。
        assert lr_steps == accelerator.num_processes

        _, grads, _ = one_update(accelerator, microbatches, token_weighted=True)
        # 5 条记录的逐条梯度 -2x²，全批均值为 -2×19/5 = -7.6。
        torch.testing.assert_close(grads[1], torch.tensor([[-7.6]]))
        accelerator.print("默认均值损失 -6.25；按全局条数加权 -7.6；学习率计划一次更新前进 2 步")
    finally:
        dist.destroy_process_group()


def main() -> None:
    with TemporaryDirectory() as directory:
        rendezvous = (Path(directory) / "gloo").as_uri()
        mp.spawn(rank_step, args=(rendezvous,), nprocs=2)


if __name__ == "__main__":
    main()
