# 第 8 篇　模型训练

| 章节 | 程序 | 核对内容 |
| --- | --- | --- |
| [8.1 PyTorch](../../chapters/ch95.html) | [optimizer_step.py](optimizer_step.py) | 将一次性迭代器中的微批与整批对照，另核对全屏蔽窗口中权重和 AdamW 步数 |
| [8.2 DDP 与 FSDP](../../chapters/ch96.html) | [ddp_step.py](ddp_step.py) | 两个 CPU 进程的梯度归约得到同一个全局 token 均值 |
| [8.2.4 Accelerate](../../chapters/ch96.html#accelerate-backends) | [accelerate_step.py](accelerate_step.py) | Accelerate 1.16.0 的累积同步时机、`backward` 对损失的缩放，以及学习率计划按进程数步进 |
| [8.3 Megatron](../../chapters/ch97.html) | [tensor_parallel.py](tensor_parallel.py) | 两个线性层按列、按行切分，归约后恢复完整计算的输出 |
| [8.4 DeepSpeed](../../chapters/ch98.html) | [zero_budget.py](zero_budget.py) | 给定精度和数据并行组大小后，逐项核算 ZeRO 的模型状态显存 |

下面五个 CPU 示例都从仓库根目录运行。除 ZeRO 示例外都使用 PyTorch 2.9.1 CPU；DDP 与 Accelerate 示例通过 Gloo 启动两个本地进程，后者另需 `accelerate==1.16.0`。张量并行示例在单进程中模拟分片，ZeRO 示例只用标准库做账。多卡框架的通信、吞吐与显存峰值需在目标硬件上测量。

~~~bash
python examples/training/optimizer_step.py
python examples/training/ddp_step.py
python examples/training/accelerate_step.py
python examples/training/tensor_parallel.py
python examples/training/zero_budget.py
~~~

双卡框架示例需要单独准备支持 CUDA/NCCL 的 PyTorch 环境。Megatron 示例对照 Megatron Core 0.20.1，用 `ColumnParallelLinear` 和 `RowParallelLinear` 复算两个分片。DeepSpeed 示例对照 0.20.2，另需支持 BF16 的双卡，使用随附配置完成一个训练步，把分片检查点和完整低精度权重写入输出目录。配置字段与调用签名已核对，这两条双卡路径待硬件实跑。[Megatron 框架程序](megatron_tp.py) · [DeepSpeed 框架程序](deepspeed_zero3.py) · [ZeRO-3 配置](zero3.json)

~~~bash
torchrun --standalone --nproc-per-node=2 examples/training/megatron_tp.py
torchrun --standalone --nproc-per-node=2 examples/training/deepspeed_zero3.py ./zero3-run
~~~

各章的经典论文、官方文档与版本固定源码汇总在[研究笔记](../RESEARCH_H_I.md)。
