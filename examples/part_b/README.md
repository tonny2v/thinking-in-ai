# 配套代码：Part B 基础实现、Part D 领域演进、Part F 学习目标、Part G 泛化评测、Part H 模型训练、Part I 模型推理、Part J Agent 与 Part K 递归自我改进

全书现在按十三篇组织：A 历史与科普导读；B 从直觉、图解和数学到代码；C 统一结构分析；D 领域模型的演进；E 学习与改进机制；第 6 篇数据：样本与特征（[示例](../data/README.md)）；F 学习目标与损失函数；G 泛化与评测；H 模型训练；I 模型推理；J Agent 与任务执行；K 递归自我改进；L 展望。B 不要求先掌握 C 的分析术语。 第 12 篇的合成实验见 [RSI 示例](../rsi/README.md)。第 13 篇的论文、实证范围与开放问题见[展望篇研究笔记](../RESEARCH_L.md)。

页面用“篇.章.节”显示编号。例如 2.1 是 Part B 第一章，2.1.1 是其中第一节。HTML 文件路径沿用原数字。

## 先装统一的 CPU 教学环境

从仓库根目录执行（Python 3.12，Linux x86-64）：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r examples/part_b/requirements.txt
```

requirements.txt 固定直接依赖，不是完整的传递依赖锁文件。GPU 按 PyTorch 官方说明安装相应 wheel。教学实验不下载外部数据或权重；统一运行器限制 CPU 线程，任何失败会以非零状态停止。

## 可独立运行的实验

```bash
# 第 2 篇，2.1–2.17：17 个基本操作、训练与经典架构实验
python examples/part_b/foundations/run_all.py
# 生成架构与 Part D 专题：15 个实验
python examples/part_b/architectures/run_all.py
# Part D 领域篇配套：6 个经典、6 个现代机制实验
python examples/part_b/run_all.py
# AI4S 与具身智能：3 个机制实验
python examples/part_b/domains/run_all.py
# Part F：11 个损失公式与梯度实验
python examples/part_f/run_all.py
# Part G：10 个泛化与评测示例，使用 Python 标准库
python examples/part_g/run_all.py
# Part H：单步更新；CPU 线程与参数服务器；单卡激活账本；DDP、Accelerate、张量分片、状态账本与长序列/MoE 并行
python examples/training/optimizer_step.py
python examples/training/cpu_threads.py
python examples/training/parameter_server.py
python examples/training/activation_memory.py
python examples/training/ddp_step.py
python examples/training/accelerate_step.py
python examples/training/tensor_parallel.py
python examples/training/zero_budget.py
python examples/training/context_expert_parallel.py
# Part I：解码、KV 缓存、调度与前缀数据结构
python examples/inference/decoding.py
python examples/inference/kv_cache.py
python examples/inference/scheduling.py
python examples/inference/block_cache.py
python examples/inference/radix_prefix.py
# Part J：工具返回值与 Toolformer 筛选、轨迹掩码与奖励更新、月报评测
python examples/part_h/tool_observation.py
python examples/part_h/trajectory_mask.py
python examples/part_h/monthly_audit.py
```

B、D、F 的 58 个 CPU 实验已执行通过。G 篇的 10 个示例和共用日志见 [Part G 运行说明](../part_g/README.md)。训练和检查对象不同：不要把无梯度错误、loss 能下降、真值表拟合、保留集成绩和真实预训练能力混为一谈。结果与未执行项见 [VALIDATION.md](VALIDATION.md)。

| 课程 | 内容 | 文件目录 |
|---|---|---|
| 2.1–2.3 PyTorch | 张量值、轴、布局、广播、索引、收缩与求导 | foundations/tensors.py、layout.py、autograd.py |
| 2.4–2.5 MLP | XOR、宽度与种子扫描、训练状态、微批次和裁剪 | foundations/mlp.py、mlp_seeds.py、training.py |
| 2.6–2.7 卷积 | 窗口、共享、残差、迁移 | foundations/convolution.py、cnn_resnet.py |
| 2.8–2.9 RNN | 时间展开、GRU、变长和有效标签 | foundations/recurrent.py、sequences.py |
| 2.10–2.11 AE/VAE | 瓶颈、重建、采样与 KL | foundations/autoencoder.py、vae.py |
| 2.12–2.13 GAN | 交替更新、模式覆盖、梯度惩罚 | foundations/gan.py、gan_diagnostics.py |
| 2.14–2.15 Attention | 显式权重、多头、交叉注意力 | foundations/attention.py、multihead.py |
| 2.16–2.17 Transformer | decoder、MLM、条件生成 | foundations/transformer.py、transformer_tasks.py |
| 2.18–2.22 生成与循环 | U-Net、DDPM、Flow Matching、MeanFlow 区间采样、Diffusion Transformer（DiT）及采样链、Loop Transformer | architectures/unet.py、diffusion.py、flow_matching.py、dit.py、diffusion_transformer.py、loop_transformer.py |
| 2.23–2.24 高效序列 | SSM/Mamba、核线性注意力、Delta 更新 | architectures/ssm.py、linear_attention.py |
| 4.1–4.6 领域演进 | 表格、时序、视觉、语言、推荐、多模态 | classic_*.py 与同领域的非 classic 脚本 |
| 4.7–4.8 AI4S | 周期晶胞、结构预测、谱算子与集合预报 | domains/ai4s_molecules.py、scientific_fields.py |
| 4.9 具身智能 | 动作块监督、示范聚合、绕行与滚动执行 | domains/embodied.py |
| 7.1–7.11 目标与损失 | 概率、预测、排序、对比、生成、偏好与复合目标 | [Part F 运行说明](../part_f/README.md) |
| 4.10–4.12 深入案例 | Llama、Qwen、RankMixer | architectures/llama.py、qwen.py、rankmixer.py |
| 4.13–4.14 语言深入案例 | GPT-2 标签与缓存对齐、DeepSeek-V3 MLA 和分组路由 | architectures/gpt2.py、deepseek_v3.py |
| 4.15–4.16 推荐深入案例 | DLRM 的 embedding bag 与点积、SASRec 的因果序列与候选打分 | architectures/dlrm.py、sasrec.py |

ContextTable 不是 TabPFN；GatedHistory 不是完整 HSTU；简化提示头不是 SAM；TinyFlowTransformer 不是预训练 DiT；类型 FFN 不是完整 BAGEL。GPT-2、Llama、Qwen 直接调用 Transformers 的小配置，使用随机权重。DeepSeek-V3、DLRM 和 SASRec 的示例单独验证正文所述机制。RankMixer 是固定槽位机制示例，不复现工业 AUC。

GAN 的更新路径检查不保证训练分布收敛；VAE 部分检查重参数化与 KL，不报告完整生成训练。合成时序和条纹成绩不能转述为真实业务表现。不同脚本的数据与预算不同，不可跨脚本直接排名。

## 正文短片段与章末完整代码

正文 119 段 Python 片段均从真实源码按 AST 抽取，带中文注释和上下文说明；36 个代码章节各有机制图，章末提供 43 份完整程序及下载链接。短片段展示当前概念，不保证脱离完整程序初始化即可单独执行。

```bash
# 修改源码后重新同步片段、完整程序与图示
python examples/part_b/book_tools/render.py
# 验证五篇链接、导航、片段与完整源码同源
python examples/part_b/book_tools/check_book.py
```

维护说明见 [book_tools/README.md](book_tools/README.md)。本地 Prism 高亮 Python/Bash，不依赖外部 CDN；验证高亮后的文本解码仍与原始源码逐字相同。

## 真实检查点：单独的可选路线

`pretrained.py` 的接口依据官方文档编写，已完成 Python 编译及命令行入口检查，**未下载或运行真实权重**。各后端需要额外依赖与模型访问条件，不由 `run_all.py` 自动执行。不能把离线实验 PASS 当成这些检查点验证成功。

以下操作会安装可选包或下载权重。建议每个后端使用独立虚拟环境，先按发布者说明配置，再运行书中入口。包和模型版本的更新可能改变 API；固定包版本、仓库提交和完整权重 SHA 后再做正式比较。不使用 `trust_remote_code=True`，也不通过脚本传递密钥。

### 表格：TabPFN-3.5-Fast

官方来源：https://github.com/PriorLabs/TabPFN

```bash
# 在独立环境安装；本次核对的发布版本，不是已运行的依赖组合
python -m pip install tabpfn==10.3.0 scikit-learn==1.9.1
python examples/part_b/pretrained.py tabpfn
```

API 显式选择 `ModelVersion.V3_5_FAST`。脚本比较合成任务的测试准确率、log loss 与树模型准确率，不构成真实数据基准。模型大小、数据限制和是否需要接受条款以对应版本说明为准；默认 `fit` 的上下文准备不能等同于梯度训练。

### 时间序列：TimesFM 3.0

官方来源：https://github.com/google-research/timesfm

该版本使用 `timesfm3` 接口，不要用旧版 PyPI 的 `timesfm` API 代替。按官方说明在仓库外的独立路径克隆代码，记录完整提交 SHA，再在其独立环境执行 `python -m pip install -e '.[torch]'`。使用官方支持的 CUDA 环境后，从本书仓库根目录执行：

```bash
python examples/part_b/pretrained.py timesfm --device cuda
```

入口采用 `google/timesfm-3.0-pytorch`、`TimesFM3Evaluator` 与 `ModelConfig`。**下载的 3.0 权重使用独立的非商业许可**，与旧版权重或代码的 Apache 2.0 不同；生产用途应按发布者许可选择相应渠道。这里不据代码许可证推断权重使用权。

### 时间序列：Chronos-2

官方来源：https://github.com/amazon-science/chronos-forecasting

```bash
python -m pip install chronos-forecasting==2.3.2 pandas==3.1.1
python examples/part_b/pretrained.py chronos --device cpu
```

入口采用 `Chronos2Pipeline` 与 `predict_df`，打印未来点与分位数预测。示例历史完全本地生成，避免额外下载数据。进一步评测使用多个真实滚动窗口，并明确过去/未来协变量。

### 视觉：DINOv3；图文：CLIP

DINOv3：https://github.com/facebookresearch/dinov3

CLIP：https://github.com/openai/CLIP

在核心环境之外补充发布者要求的图像处理依赖（例如 Pillow 与兼容的 torchvision），使用本地图像：

```bash
python examples/part_b/pretrained.py dino --image /path/to/image.jpg
python examples/part_b/pretrained.py clip --image /path/to/image.jpg --candidates 'a photo of a cat' 'a photo of a dog'
```

DINO 示例用 `facebook/dinov3-convnext-tiny-pretrain-lvd1689m`：这是 ConvNeXt 分支，不是本章离线 ViT。CLIP 示例用 `openai/clip-vit-base-patch32`。某些视觉检查点需要事先在模型平台接受许可。候选 softmax 是相对于给定文字列表的结果，不是开放世界校准置信度。

### 语言：Qwen3

官方来源：https://github.com/QwenLM/Qwen3

```bash
python examples/part_b/pretrained.py qwen --prompt '解释 KV 缓存保存了什么。'
```

默认 `Qwen/Qwen3-0.6B`，CPU float32，使用正式聊天模板并关闭思考模式。该路线会下载约 0.6B 参数的权重，还需额外内存与磁盘；不是离线小配置。`--device cuda` 可显式切换设备，本例仍使用 float32，不承诺最佳显存效率。

DINO、CLIP、Qwen 接受 `--revision FULL_MODEL_COMMIT_SHA`，默认 `main` 方便首次试用，但会漂移；输出实际检查点提交信息。TabPFN、TimesFM、Chronos 使用各自加载器，需要按其说明另外锁定检查点与缓存。访问要求请通过模型平台完成，不要把令牌写入源码。

### 其他架构的官方工程入口

- SAM 3 / 3.1：https://github.com/facebookresearch/sam3
- DiT：https://github.com/facebookresearch/DiT
- HSTU：https://github.com/facebookresearch/generative-recommenders
- Mamba：https://github.com/state-spaces/mamba
- LLaDA：https://github.com/ML-GSAI/LLaDA
- BAGEL：https://github.com/ByteDance-Seed/Bagel

这些系统的环境、数据、权重与硬件差异较大，正文解释架构与实验设计，不提供“已复现完整工程”的声明。采用官方配置后，应记录验证范围与失败项。

## Part E 学习与改进

Part E 保留原来的梯度、知识与强化学习三章（5.2–5.4），新增反馈总览 5.1、自动研究 5.5、GEPA 反思演化 5.6、嵌套优化 5.7 与反馈检验 5.8。共八章、五张新增图；可微参数训练与系统级搜索明确区分。没有运行真实 autoresearch/GEPA 优化，也没有为其报告效果数字。来源固定提交与范围见 [../part_e/SOURCES.md](../part_e/SOURCES.md)。

## SSM / Linear Attention / Diffusion Transformer 的验证边界

SSM 比较固定系数递推与卷积，并检查简化选择性状态，不是完整 Mamba。线性注意力比较正核矩阵与递推/分块状态，另验证 delta 校正；不声称等价于 softmax attention。Diffusion Transformer 训练 4 通道、8×8 的高斯合成 latent 噪声预测并运行完整反向链；不是图像生成质量评测。单独下载 diffusion_transformer.py 时需保留同目录 dit.py。

## 新领域的验证范围

4.7 的程序在一个正交晶胞里找最近周期像，并用有限差分复核力。4.8 用 32 点网格的初值与下一帧拟合谱乘子，在 64 点网格上检验五步预报，再对降水集合计算 Brier 分数。4.9 在二维桌面任务中比较动作误差、绕障成功和目标移动后的响应。这些结果都来自本地 CPU 教学实验。相关模型的一手资料见 [domains/SOURCES.md](domains/SOURCES.md)。
