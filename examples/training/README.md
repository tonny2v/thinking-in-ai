# 第 9 篇　模型训练

| 章节 | 程序 | 核对内容 |
| --- | --- | --- |
| [9.1 PyTorch](../../chapters/ch95.html) | [optimizer_step.py](optimizer_step.py) | 将一次性迭代器中的微批与整批对照，另核对全屏蔽窗口中权重和 AdamW 步数 |
| [9.2 训练诊断](../../chapters/ch127.html) | [signal_rank.py](signal_rank.py)、[update_curvature.py](update_curvature.py) | 初始损失对 ln C、反传依赖测试抓掩码与 view/transpose 错误；50 层 ReLU 的逐层 RMS 对 He 递推、tanh Jacobian 谱、有效秩/PR/稳定秩、注意力秩坍缩及 Pre-LN 对照、He 递推的 100 种子涨落、dead/τ-dormant；AdamW 稳态更新 RMS 0.229η、逐层更新比、μP 坐标检查、B_simple 三种估计、HVP 幂迭代与 2/η 稳定性边缘、llm.c 式 z 分数跳步、fp16 首个非有限模块与 where 梯度陷阱（CPU 上各约 4–8 秒） |
| [9.3 单机 CPU 训练](../../chapters/ch112.html) | [cpu_threads.py](cpu_threads.py) | intra-op/inter-op 线程池的设定规则、线程数对更新的影响（容差内一致）、DataLoader worker 的线程数与种子、流式数据切分，以及 CPU 上 BF16 autocast 的算子 dtype；`--bench` 可选打印本机多进程超额订阅计时 |
| [9.4 参数服务器](../../chapters/ch113.html) | [parameter_server.py](parameter_server.py) | 4 个 CPU 进程经 `torch.distributed.rpc` 组成 2 个 server 分片与 2 个 worker：稀疏 pull 只带本批 id、空 push 推进时钟、BSP 结果等于同步 SGD；单进程事件模拟核对 SSP 读保证，并在教学设定下比较 s=0/1/3 与 ASP |
| [9.5 单卡显存与吞吐](../../chapters/ch114.html) | [activation_memory.py](activation_memory.py) | 实测 FP32 Adam 16 B/参数与每层保存的激活字节；逐层检查点梯度逐位相同、前向次数翻倍；BF16 autocast 的激活与权重副本；`torch.compile` 断图与重编译 |
| [9.6 DDP](../../chapters/ch96.html) | [ddp_step.py](ddp_step.py) | 两个 CPU 进程的梯度归约得到同一个全局 token 均值 |
| [9.6.3 Accelerate](../../chapters/ch96.html#accelerate-backends) | [accelerate_step.py](accelerate_step.py) | Accelerate 1.16.0 的累积同步时机、`backward` 对损失的缩放，以及学习率计划按进程数步进 |
| [9.7 FSDP2 与 ZeRO](../../chapters/ch98.html) | [zero_budget.py](zero_budget.py) | 给定精度和数据并行组大小后，逐项核算 ZeRO 的模型状态显存 |
| [9.8 Megatron](../../chapters/ch97.html) | [tensor_parallel.py](tensor_parallel.py) | 两个线性层按列、按行切分，归约后恢复完整计算的输出 |
| [9.9 序列、上下文与专家并行](../../chapters/ch115.html) | [context_expert_parallel.py](context_expert_parallel.py) | 单进程模拟多个 rank：序列并行与整层一致；Ring Attention 与 Ulysses 等于整段注意力；之字形切分平衡因果负载；MoE 容量丢弃与 EP dispatch/combine 对照稠密参照；16 卡并行组编号 |

下面十一个 CPU 示例都从仓库根目录运行。除 ZeRO 账本外都使用 PyTorch 2.9.1 CPU。DDP、Accelerate 与参数服务器示例启动多个本地进程（Gloo / RPC），Accelerate 示例另需 `accelerate==1.16.0`；序列、上下文与专家并行示例在单进程中模拟各 rank。多卡框架的通信、吞吐与显存峰值需在目标硬件上测量。

~~~bash
python examples/training/optimizer_step.py
python examples/training/signal_rank.py
python examples/training/update_curvature.py
python examples/training/cpu_threads.py
python examples/training/parameter_server.py
python examples/training/activation_memory.py
python examples/training/ddp_step.py
python examples/training/accelerate_step.py
python examples/training/zero_budget.py
python examples/training/tensor_parallel.py
python examples/training/context_expert_parallel.py
~~~

双卡框架示例需要单独准备支持 CUDA/NCCL 的 PyTorch 环境。Megatron 示例对照 Megatron Core 0.20.1，用 `ColumnParallelLinear` 和 `RowParallelLinear` 复算两个分片。DeepSpeed 示例对照 0.20.2，另需支持 BF16 的双卡，使用随附配置完成一个训练步，把分片检查点和完整低精度权重写入输出目录。配置字段与调用签名已核对，这两条双卡路径待硬件实跑。[Megatron 框架程序](megatron_tp.py) · [DeepSpeed 框架程序](deepspeed_zero3.py) · [ZeRO-3 配置](zero3.json)

~~~bash
torchrun --standalone --nproc-per-node=2 examples/training/megatron_tp.py
torchrun --standalone --nproc-per-node=2 examples/training/deepspeed_zero3.py ./zero3-run
~~~

各章的经典论文、官方文档与版本固定源码汇总在[研究笔记](../RESEARCH_H_I.md)。
