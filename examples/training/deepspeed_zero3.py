"""用 DeepSpeed 0.20.2 训练一个标量权重，写分片检查点并导出 BF16 权重。"""

import argparse
from pathlib import Path

import deepspeed
import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, help="存放本次实验文件的共享目录")
    args = parser.parse_args()
    model = torch.nn.Linear(1, 1, bias=False)
    # torchrun 提供 rank 环境变量，initialize 建组并按配置封装模型与优化器。
    engine, _, _, _ = deepspeed.initialize(
        model=model, model_parameters=model.parameters(),
        config=str(Path(__file__).with_name("zero3.json")),
    )
    try:
        x = torch.tensor([[float(dist.get_rank() + 1)]], dtype=torch.bfloat16, device=engine.device)
        prediction = engine(x)
        loss = (prediction.float() - 2 * x.float()).square().mean()
        engine.backward(loss)
        engine.step()

        # 所有 rank 用同一标签保存各自的分片，也共同参加导出时的参数聚合。
        engine.save_checkpoint(str(args.output / "checkpoints"), tag="step1",
                               client_state={"microbatches_per_rank": 1})
        engine.save_16bit_model(str(args.output / "inference"))
        dist.barrier()
        if dist.get_rank() == 0:
            state = torch.load(args.output / "inference" / "pytorch_model.bin",
                               map_location="cpu", weights_only=True)
            assert state["weight"].shape == (1, 1) and state["weight"].dtype == torch.bfloat16
            print("完整 BF16 权重", state["weight"].item())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
