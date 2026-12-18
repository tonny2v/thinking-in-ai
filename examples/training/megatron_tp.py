"""用 Megatron Core 0.20.1 在两张 CUDA 卡上复现 9.11 的张量分片。"""

import os

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.transformer.transformer_config import TransformerConfig


def check_parallel_mlp():
    # 与手算例相同，每个 rank 都拿到同一个 [序列, 批量, 输入维] 张量。
    config = TransformerConfig(
        num_layers=1, hidden_size=2, num_attention_heads=2, tensor_model_parallel_size=2,
        use_cpu_initialization=False, perform_initialization=False,
        gradient_accumulation_fusion=False,
    )
    up = ColumnParallelLinear(2, 4, config=config, init_method=torch.nn.init.zeros_,
                              bias=False, gather_output=False)
    down = RowParallelLinear(4, 2, config=config, init_method=torch.nn.init.zeros_,
                             bias=False, input_is_parallel=True, skip_bias_add=False)
    # 接口权重按 [输出维, 输入维] 存储。依照 TP rank 写入已知矩阵的本地部分。
    rank = parallel_state.get_tensor_model_parallel_rank()
    up_weight = torch.tensor([[1., 0.], [0., 1.], [2., 1.], [-1., 1.]])
    down_weight = torch.tensor([[1., 0., 1., 2.], [0., 1., 1., 0.]])
    with torch.no_grad():
        up.weight.copy_(up_weight.chunk(2, dim=0)[rank])
        down.weight.copy_(down_weight.chunk(2, dim=1)[rank])
        x = torch.tensor([[[1., 2.]]], device=up.weight.device)
        hidden, _ = up(x)
        output, _ = down(hidden.relu())
    torch.testing.assert_close(output, x.new_tensor([[[7., 6.]]]))
    print(f"TP rank {rank} 的局部激活 {hidden.tolist()}，归约结果 {output.tolist()}")


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        if dist.get_world_size() != 2:
            raise ValueError("本例需要恰好两个 torchrun 进程。")
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=2)
        check_parallel_mlp()
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
