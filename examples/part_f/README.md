# Part F：学习目标与损失函数

本篇按“任务 → 输出含义 → 目标推导 → 归约与梯度 → 评价局限”讲解，配合 Part E 的反馈与更新机制。11 个小程序以 PyTorch 合成张量验证数学关系，不下载模型或数据，不运行真实任务训练。

在仓库根目录运行（Python 3.10+，安装 PyTorch）：

```bash
python examples/part_f/run_all.py
```

也可单独运行，例如：

```bash
python examples/part_f/classification.py
```

| 章节 | 程序 | 核对内容 |
| --- | --- | --- |
| 7.1 | objectives.py | NLL=CE、归约尺度、成本阈值 |
| 7.2 | classification.py | 稳定 BCE、平滑 CE/KL、focal、正类权重 |
| 7.3 | regression.py | Huber 梯度、分位数、高斯 NLL |
| 7.4 | structured.py | 有效掩码、空类 Dice 约定、能量/力梯度 |
| 7.5 | ranking.py | BPR、hinge、平移不变性、候选分母 |
| 7.6 | contrastive.py | InfoNCE、双向 CLIP 式损失、温度与熵 |
| 7.7 | sequence.py | 目标移位、有效 token、PPL/bpb 单位 |
| 7.8 | latent_adversarial.py | 高斯 KL、重参数化、ELBO 项、GAN 梯度 |
| 7.9 | diffusion_flow.py | 噪声/x₀/速度误差换算与时间权重，MeanFlow 的 JVP、零长度区间和停止梯度 |
| 7.10 | policy_preference.py | 优势符号、PPO 代理裁剪、GRPO 与 GSPO 的裁剪粒度及梯度、DPO 分差 |
| 7.11 | multiobjective.py | 梯度冲突、权重与驻点 |

所有程序含中文注释。正文的短片段和章末完整代码由本目录源码生成，避免复制后失配：

```bash
python examples/part_b/book_tools/render.py
python examples/part_b/book_tools/check_book.py
```

生成清单中的 `@/` 表示仓库根路径；原 Part B 相对路径继续有效。生成器不执行程序；`run_all.py` 才执行本篇数值检查。正文中的短片段可能使用前文已初始化的变量，独立运行应使用章末完整源码。

2026-11-29 验证环境：Python 3.12、PyTorch 2.9.1+cpu。11 个程序全部通过。它们验证公式与实现关系，不是模型效果、校准、生成质量或强化学习收敛的证据。序列示例中的 12 字节是单位换算假设；ELBO 示例使用恒等解码与零观测；GAN、PPO 与 DPO 只核对给定张量上的局部梯度。
