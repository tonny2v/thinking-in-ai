# Part B：从张量到模型，原理与代码

配套 Part B 导读、第 28–36 章基础课程和第 37–42 章领域串讲。代码使用 PyTorch 与 Hugging Face Transformers；正文中的完整源码与这些文件一致。

## 前八部分：九个基础课程实验

顺序是张量与自动求导 → MLP → 卷积 → RNN → 自编码器 / VAE → GAN → 注意力 → Transformer。

| 部分 | 章节 | 源码 | 观察什么 |
|---|---|---|---|
| 一：PyTorch | 28–29 | foundations/tensors.py、autograd.py | 数值、轴、布局、广播、索引、求导、detach |
| 二：MLP | 30 | foundations/mlp.py | XOR、非线性与仿射合并 |
| 三：卷积 | 31 | foundations/convolution.py | 窗口、边缘、unfold、通道、输出尺寸 |
| 四：RNN | 32 | foundations/recurrent.py | 手动时间展开、GRU 记忆 |
| 五：自编码器 | 33 | foundations/autoencoder.py | 重建、瓶颈、VAE 重参数化与 KL |
| 六：GAN | 34 | foundations/gan.py | 交替更新与 G/D 梯度隔离 |
| 七：注意力 | 35 | foundations/attention.py | 显式权重、SDPA、掩码方向 |
| 八：Transformer | 36 | foundations/transformer.py | pre-norm decoder、位置、因果标签与训练 |

配置下面的统一环境后，在仓库根目录运行：

```bash
python examples/part_b/foundations/run_all.py
```

九个示例不下载外部数据或权重。XOR 是真值表拟合；GRU、AE 与 decoder 是小型合成任务；VAE 仅检查求导；GAN 只验证更新路径，不保证分布收敛。不要把这些实验当作真实领域评测。

页面使用仓库本地 Prism 1.30.0 高亮 Python 与 Bash；语法颜色不改变源码或复制结果，不依赖外部 CDN。

## 第九部分：领域演进与现代模型的 CPU 离线实验

从仓库根目录执行（Python 3.12，Linux x86-64）：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r examples/part_b/requirements.txt
python examples/part_b/run_all.py
```

本环境已用以上直接依赖版本执行十二项实验：每个领域先运行经典路线，再运行原有现代机制实验。requirements.txt 固定直接依赖，并非完整的传递依赖锁文件。使用 GPU 时按 PyTorch 官方安装说明选择 CUDA wheel。脚本不需要 GPU，不下载数据或检查点；统一入口启用 Hugging Face 离线模式并限制 CPU 线程。运行时间取决于 CPU 资源，新增训练实验在较慢环境可能需要数分钟。单独运行脚本也可设置 `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`。

| 脚本 | 检查对象 | 能证明什么 |
|---|---|---|
| classic_tabular.py | 逻辑回归、MLP、梯度提升树、字段注意力 | 同一保留集的分类对照；字段梯度 |
| classic_timeseries.py | 最后值、季节性、自回归、GRU、TCN | 时间切分预测；TCN 未来隔离 |
| classic_vision.py | CNN、残差块、冻结特征 | 条纹分类训练、捷径与冻结参数 |
| classic_language.py | 词袋分类器、GRU 语言模型 | 合成分类训练、顺序与 next-token 损失 |
| classic_recommendation.py | FM、双塔、DIN、SASRec 简化块 | 交互恒等式、候选条件化、因果性与梯度 |
| classic_multimodal.py | 早期、后期、门控融合 | 互补信息任务上的训练对照 |
| tabular.py | 字段与行注意力、标签上下文 | 上下文重排不变、查询隔离、标签敏感与梯度 |
| timeseries.py | 因果 patch 模型、合成任务训练 | 在保留的合成任务上优于重复最后值 |
| vision.py | ViT、提示掩码与时间条件流模型 | patch 等价、冻结主干、提示/时间梯度、积分方向 |
| language.py | 真实 Qwen3 小配置、独立的简化 MoE | 因果性、KV 缓存等价、标签错位、稀疏专家梯度 |
| recommendation.py | 简化 HSTU 机制、残差量化 | 因果性、下一物品梯度、合法前缀及碰撞映射 |
| multimodal.py | 真实 CLIP 小配置、简化类型专家 | 双塔独立、对比损失、类型分支梯度 |

随机权重没有任务能力。经典路线包含多个小型合成训练实验；原有现代机制实验除时序模型外主要检查计算图。这里不训练出完整的领域基础模型。ContextTable 不是 TabPFN；GatedHistory 不是 HSTU 复现；提示头不是 SAM；TinyFlowTransformer 不是 DiT 检查点；类型专家不是完整 BAGEL。模型缩小后的结构性质不等于预训练能力评测。

### 本次执行记录

日期：2026-11-28。经典与扩展实验的结果分别记录；两种时序脚本的数据生成方式不同，不应跨脚本比较数值。原有 patch 时序模型 MAE 0.0366，对照最后值 MAE 0.2828（种子见源码）。这些结果不可推广为基础模型性能排行。最终逐项输出见 [VALIDATION.md](VALIDATION.md)。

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
