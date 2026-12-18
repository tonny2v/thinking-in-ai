# 第 9 篇　模型训练

| 章节 | 程序 | 核对内容 |
| --- | --- | --- |
| [9.1 PyTorch](../../chapters/ch95.html) | [optimizer_step.py](optimizer_step.py) | 将一次性迭代器中的微批与整批对照，另核对全屏蔽窗口中权重和 AdamW 步数 |
| [9.2 训练诊断总纲](../../chapters/ch127.html) | [diag_basics.py](diag_basics.py) | 初始损失对 ln C；反传依赖测试抓出掩码错一位与 view/transpose 错误；激活检查点下 hook 的触发次数；RMSNorm 自定义反向漏项与保存中间量分别由 gradcheck 与 gradgradcheck 抓到；fp64/fp32 有限差分误差的 U 形曲线；四项单元测试对四种埋入错误；softmax 后再交叉熵的损失下界；零输入、打乱标签对照与先验闭式基线；续训逐位一致与四种漏存；10 种子 A/A、A/B 与配对 t（CPU 约 8 秒） |
| [9.3 数值与信号诊断](../../chapters/ch128.html) | [signal_numerics.py](signal_numerics.py) | fp16 下首个非有限模块（朴素 softmax 作正对照，nn.Softmax 作负对照）、where 梯度陷阱与 detect_anomaly；50 层 ReLU 的逐层 RMS 对 He 递推，以及 100 个种子下的涨落带；tanh 平均场的 χ1、临界 σw²=1.7610、ξ_c，与宽 1000 模拟对照；32 层 tanh 的 Jacobian 谱；在 Xiong 简化块上比较无归一化残差 α=1 与 1/√L，以及 Pre-LN/Post-LN 引理 2、定理 1 的标度；μP 坐标检查的宽度斜率（CPU 单线程约 12 秒） |
| [9.4 表示诊断](../../chapters/ch129.html) | [representation_diag.py](representation_diag.py) | 有效秩、参与率、稳定秩对照闭式；He 网络第 50 层五种秩读数，matrix_rank 读到的是死单元留下的结构秩；TwoNN 在平坦、弯曲、加噪的 5 维流形上随抽稀的估计，对照 PCA-90% 主成分数；注意力秩坍缩与 Pre-LN 对照；Neural Collapse 的 NC1、ETF 与自对偶，有无权重衰减、训练集与新样本；dead 与 τ-dormant；注意力熵、α₁ 与 Sink_0.3 随 ‖W_QK‖₂ 的变化及 Zhai 下界；CKA 的不变性、有偏与去偏在随机对照上的差别、一个离群坐标造成的结论翻转（闭式、互近邻、标准化）；各向异性余弦（CPU 约 6 秒） |
| [9.5 优化动态诊断](../../chapters/ch130.html) | [update_curvature.py](update_curvature.py)、[curvature_landscape.py](curvature_landscape.py) | 逐层更新比（SGD 跨 5 个数量级，AdamW 抹平），AdamW 稳态更新 RMS 0.229η；B_simple 的闭式、逐样本与两档批量三种估计，梯度多样性 nΔS=1+B_simple；HVP 幂迭代，二次型与全批量 GD 的 2/η 稳定性边缘；llm.c 式 z 分数跳步。Adam ε 地板 c·s/(s+ε) 与损失缩放训练；Hutchinson 迹与两种探针的方差；SLQ 谱密度对照完整 Hessian，含不重正交化对照（λmax 重复 4 次，密度 L1 不变）；线性模式连通性壁垒与 1D 插值 |
| [9.6 单机 CPU 训练](../../chapters/ch112.html) | [cpu_threads.py](cpu_threads.py) | intra-op/inter-op 线程池的设定规则、线程数对更新的影响（容差内一致）、DataLoader worker 的线程数与种子、流式数据切分，以及 CPU 上 BF16 autocast 的算子 dtype；`--bench` 可选打印本机多进程超额订阅计时 |
| [9.7 参数服务器](../../chapters/ch113.html) | [parameter_server.py](parameter_server.py) | 4 个 CPU 进程经 `torch.distributed.rpc` 组成 2 个 server 分片与 2 个 worker：稀疏 pull 只带本批 id、空 push 推进时钟、BSP 结果等于同步 SGD；单进程事件模拟核对 SSP 读保证，并在教学设定下比较 s=0/1/3 与 ASP |
| [9.8 单卡显存与吞吐](../../chapters/ch114.html) | [activation_memory.py](activation_memory.py) | 实测 FP32 Adam 16 B/参数与每层保存的激活字节；逐层检查点梯度逐位相同、前向次数翻倍；BF16 autocast 的激活与权重副本；`torch.compile` 断图与重编译 |
| [9.9 DDP](../../chapters/ch96.html) | [ddp_step.py](ddp_step.py) | 两个 CPU 进程的梯度归约得到同一个全局 token 均值 |
| [9.9.3 Accelerate](../../chapters/ch96.html#accelerate-backends) | [accelerate_step.py](accelerate_step.py) | Accelerate 1.16.0 的累积同步时机、`backward` 对损失的缩放，以及学习率计划按进程数步进 |
| [9.10 FSDP2 与 ZeRO](../../chapters/ch98.html) | [zero_budget.py](zero_budget.py) | 给定精度和数据并行组大小后，逐项核算 ZeRO 的模型状态显存 |
| [9.11 Megatron](../../chapters/ch97.html) | [tensor_parallel.py](tensor_parallel.py) | 两个线性层按列、按行切分，归约后恢复完整计算的输出 |
| [9.12 序列、上下文与专家并行](../../chapters/ch115.html) | [context_expert_parallel.py](context_expert_parallel.py) | 单进程模拟多个 rank：序列并行与整层一致；Ring Attention 与 Ulysses 等于整段注意力；之字形切分平衡因果负载；MoE 容量丢弃与 EP dispatch/combine 对照稠密参照；16 卡并行组编号 |

下面十四个 CPU 示例都从仓库根目录运行。除 ZeRO 账本外都使用 PyTorch 2.9.1 CPU。DDP、Accelerate 与参数服务器示例启动多个本地进程（Gloo / RPC），Accelerate 示例另需 `accelerate==1.16.0`；序列、上下文与专家并行示例在单进程中模拟各 rank。多卡框架的通信、吞吐与显存峰值需在目标硬件上测量。

~~~bash
python examples/training/optimizer_step.py
python examples/training/diag_basics.py
python examples/training/signal_numerics.py
python examples/training/representation_diag.py
python examples/training/update_curvature.py
python examples/training/curvature_landscape.py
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
