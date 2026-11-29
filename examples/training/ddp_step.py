"""在本地启动两个 CPU rank，验证 DDP 梯度平均与不等长样本的归约。"""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel


def rank_step(rank, rendezvous):
    torch.set_num_threads(1)
    world_size = 2
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(1)
        ddp = DistributedDataParallel(model)
        optimizer = torch.optim.SGD(ddp.parameters(), lr=0.1)
        shard = torch.tensor([[1.0]]) if rank == 0 else torch.tensor([[2.0], [3.0]])
        count = torch.tensor(len(shard))
        dist.all_reduce(count, op=dist.ReduceOp.SUM)

        optimizer.zero_grad(set_to_none=True)
        squared_error = (ddp(shard) - 2 * shard).square().sum()
        # 默认 DDP 会在 rank 间平均梯度，先乘组大小，抵消平摊。
        loss = squared_error * world_size / count
        loss.backward()
        torch.testing.assert_close(model.weight.grad, torch.tensor([[-28.0 / 3]]))
        optimizer.step()
        torch.testing.assert_close(model.weight, torch.tensor([[1 + 2.8 / 3]]))
        print(f"rank {rank}：{len(shard)} 条记录，更新后权重 {model.weight.item():.6f}")
    finally:
        dist.destroy_process_group()


def main() -> None:
    with TemporaryDirectory() as directory:
        rendezvous = (Path(directory) / "gloo").as_uri()
        mp.spawn(rank_step, args=(rendezvous,), nprocs=2)


if __name__ == "__main__":
    main()
