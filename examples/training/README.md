# 第 8 篇　模型训练

| 章节 | 程序 | 核对内容 |
| --- | --- | --- |
| [8.1 PyTorch](../../chapters/ch95.html) | [optimizer_step.py](optimizer_step.py) | 一个完整 batch 与两个有效 token 数不同的微批次得到相同梯度 |
| [8.2 DDP 与 FSDP](../../chapters/ch96.html) | [ddp_step.py](ddp_step.py) | 两个 CPU 进程的梯度归约得到同一个全局 token 均值 |
| [8.3 Megatron](../../chapters/ch97.html) | [tensor_parallel.py](tensor_parallel.py) | 两个线性层按列、按行切分，归约后恢复完整计算的输出 |
| [8.4 DeepSpeed](../../chapters/ch98.html) | [zero_budget.py](zero_budget.py) | 给定精度和数据并行组大小后，逐项核算 ZeRO 的模型状态显存 |

在仓库根目录运行。前三个程序使用 PyTorch 2.9.1 CPU，DDP 示例通过 Gloo 启动两个本地进程。张量并行示例在单进程中模拟分片，ZeRO 示例只用标准库做账。多卡框架的通信、吞吐与显存峰值需在目标硬件上测量。

~~~bash
python examples/training/optimizer_step.py
python examples/training/ddp_step.py
python examples/training/tensor_parallel.py
python examples/training/zero_budget.py
~~~

各章的经典论文、官方文档与版本固定源码汇总在[研究笔记](../RESEARCH_H_I.md)。
