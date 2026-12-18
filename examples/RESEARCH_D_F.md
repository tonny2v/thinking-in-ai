# 第 4–7 篇逐章研究核对

核对日期为 2026 年 11 月 29 日。覆盖第 4 篇「领域模型的演进」、第 5 篇「学习与改进机制」和第 7 篇「学习目标与损失函数」的 35 章。每个条目写明所用的一手材料及其在正文中的作用。对于经典工作，重点追溯反复被后续模型或损失函数采用的设计。对于近期研究，优先选能澄清机制、比较条件或指标边界的论文、技术报告与发布记录。

能读取论文正文时按相关章节核对；只取得论文元数据、摘要或作者实现时，在相应条目标明。教学示例中的比较方案用来说明怎样检验结论。论文规模实验与发布方榜单未作独立复现。

## 第 4 篇　领域模型的演进

核对日期为 2026-11-29。以下记录注明所读的一手材料类型。预印本、项目维护者测试和同行评议论文在书中按各自来源标注。复现实验在正文中作为设计建议，未运行新增模型检查点。

### 4.1　表格学习：从线性模型、树与 MLP 到 TabPFN

[正文](../chapters/ch50.html)

- **2016 · XGBoost。** 读作者维护的树提升推导，核对二阶目标近似、叶权重的闭式解和叶数正则。写入正文的 `-G/(H+λ)` 是在选定树结构后的叶权重解，用于解释新增树为什么能按分支拟合交互。正文原有 HistGradientBoosting 实验，解释时将实现细节归回各自的库。[论文索引](https://arxiv.org/abs/1603.02754) · [已读官方推导源码](https://github.com/dmlc/xgboost/blob/master/doc/tutorials/model.rst)
- **2026 · TabICLv2、TabPFN 3.5。** 查 TabICLv2 官方论文元数据和列嵌入、行交互、跨行推理的实际模块，核对上下文缓存可复用。查 TabPFN 官方版本记录和 3.5 报告元数据。比较建议集中在固定支持集的建缓存成本、重复查询和标签更新后的成本。未比较发布方自测的榜单分数。[TabICLv2 论文索引](https://arxiv.org/abs/2602.11139) · [已读 TabICLv2 实现](https://github.com/soda-inria/tabicl/blob/main/src/tabicl/_model/tabicl.py) · [TabPFN 3.5 报告索引](https://arxiv.org/abs/2609.17895) · [已读 TabPFN 官方版本记录](https://github.com/PriorLabs/TabPFN)

### 4.2　时间序列：从朴素预测、GRU 与 TCN 到基础模型

[正文](../chapters/ch51.html)

- **2008 · ARIMA 和 ETS。** 查 Hyndman、Khandakar 论文书目信息，读作者的 `arima.R` 和 `ets.R`。两套实现引出差分与创新项、指数平滑状态的不同含义。正文保留季节朴素方法和 AR/GRU/TCN 的同任务对照。[论文](https://doi.org/10.18637/jss.v027.i03) · [已读 ARIMA 实现](https://github.com/robjhyndman/forecast/blob/master/R/arima.R) · [已读 ETS 实现](https://github.com/robjhyndman/forecast/blob/master/R/ets.R)
- **2024–2026 · GIFT-Eval、Chronos-2、TimesFM 3.0。** 读 GIFT-Eval 官方分类及 `testdata_leakage` 规则，核对“预训练见过训练划分”和“见过测试划分”的区别。查 Chronos-2 报告元数据并读实现构造分组时刻掩码的代码。读 TimesFM 2026 年 8 月版本及协变量接口，确认原生多变量、仅历史协变量和未来已知协变量。对照不同系列应在同一滚动预测起点、可用数据和分位点上跑。[已读 GIFT-Eval 评测协议](https://github.com/SalesforceAIResearch/gift-eval) · [Chronos-2 报告索引](https://arxiv.org/abs/2510.15821) · [已读 Chronos-2 实现](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/model.py) · [已读 TimesFM 官方文档](https://github.com/google-research/timesfm)

### 4.3　图像与视频：从 CNN、ResNet 与 ViT 到基础模型

[正文](../chapters/ch52.html)

- **2017 · Mask R-CNN。** 查官方 Detectron 的 ResNet-FPN 配置和原文入口，沿多尺度主干、候选区域、RoIAlign 到框与掩码头的路径补充实例分割。配置是一组模型的具体证据，不能外推到所有检测器。[论文索引](https://arxiv.org/abs/1703.06870) · [已读作者配置](https://github.com/facebookresearch/Detectron/blob/main/configs/12_2017_baselines/e2e_mask_rcnn_R-50-FPN_1x.yaml)
- **2026 · V-JEPA 2.1。** 读作者仓库的 2026 年 3 月记录和架构说明，核对可见及遮挡位置的稠密预测、中间监督、图像和视频分别 token 化。对照 SAM 2/3.1 的可提示输出，补充时间顺序干预和逐帧表征检查。正文中的干预是实验建议，未把作者榜单当成该试验结果。[预印本索引](https://arxiv.org/abs/2603.14482) · [已读作者实现与说明](https://github.com/facebookresearch/vjepa2) · [已读 SAM 3 官方发布记录](https://github.com/facebookresearch/sam3)

### 4.4　自然语言：从词袋、RNN 与 Transformer 到大模型

[正文](../chapters/ch53.html)

- **2019 · BERT。** 读开源预训练样本构造及注意力实现，核对掩码位置的标签、句对训练信号与编码器可见范围。正文把其与已讲过的 GPT-2 下一 token 路线并列，解释在已知整句的分类中，预训练表示怎样变成任务预测。[论文](https://aclanthology.org/N19-1423/) · [已读样本构造](https://github.com/google-research/bert/blob/master/create_pretraining_data.py) · [已读模型代码](https://github.com/google-research/bert/blob/master/modeling.py)
- **2026 · Qwen3.5。** 查 Qwen3.5 397B-A17B 的 2 月记录，读 Transformers 中 MoE 配置，核对文本与视觉各自配置、默认每四层一次全注意力。近年的语言与多模态模型仍有其他设计；这里选择能用明确代码核查的混合注意力案例。建议区分 KV、递归状态、专家所在设备和真实批大小。[已读 Qwen 模型记录](https://github.com/QwenLM/Qwen3.5) · [已读 Transformers MoE 配置](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/configuration_qwen3_5_moe.py)

### 4.5　推荐系统：从 FM、双塔与序列建模到生成式推荐

[正文](../chapters/ch54.html)

- **2016 · Wide & Deep。** 核对会议论文书目和 TensorFlow 维护的特征交叉与 Wide/Deep 实现资料。正文沿一条曝光记录解释显式稀疏交叉和深层嵌入形成的非线性交互，衔接 FM 与双塔目录检索。作者论文 PDF 未能在当前网络直接取回。[论文](https://doi.org/10.1145/2988450.2988454) · [已读 TensorFlow 特征交叉示例](https://github.com/tensorflow/docs/blob/master/site/en/tutorials/estimator/linear.ipynb) · [已读 TensorFlow 排序实现](https://github.com/tensorflow/models/blob/master/official/recommendation/ranking/task.py)
- **2025 预印本、2026 开源 · OpenOneRec。** 查作者仓库的元数据、1 月发布记录、Qwen3 主干、物品 token 输入示例和 RecIF-Bench 四类任务。正文用同一个历史的下一物品、带条件推荐和解释任务说明输出接口改变。作者项目材料支撑任务定义，未独立复现其工业数据或基准数值。[技术报告索引](https://arxiv.org/abs/2512.24762) · [已读作者发布与评测](https://github.com/Kuaishou-OneRec/OpenOneRec)

### 4.6　多模态：从特征融合到对齐与统一生成

[正文](../chapters/ch55.html)

- **2021–2023 · CLIP 和 BLIP-2。** 两篇都读了 PMLR 全文。核对 CLIP 图文相似度矩阵的对角配对、对称对比目标、零样本分类提示词。核对 BLIP-2 第 3 节冻结编码器和 LLM、实验中的 32 个可学习查询，以及先对齐再生成的两阶段训练。[已读 CLIP 全文](https://proceedings.mlr.press/v139/radford21a.html) · [已读 BLIP-2 全文](https://proceedings.mlr.press/v202/li23q.html)
- **2026 · Kimi K2.5。** 读作者 PDF 第 4.2–4.3 节，核对 MoonViT-3D、MLP 投影、K2 MoE 的分工、最多四帧共享时空注意力与投影前时间池化。正文给出可测的 token 数和首 token 延迟，以及静态图和运动顺序两类问题。技术报告中的效果由作者报告，保留为架构依据。[已读作者报告 PDF](https://github.com/MoonshotAI/Kimi-K2.5/blob/master/tech_report.pdf) · [已读作者仓库](https://github.com/MoonshotAI/Kimi-K2.5)

### 4.7　AI4S：从分子图到结构与材料模型

[正文](../chapters/ch61.html)

- **2017 · SchNet。** 查论文元数据，读 SchNetPack 的距离展开、连续滤波器和邻居聚合，再与既有 MACE 部分的方向和高阶信息对照。新增研究内容聚焦原子尺度能量、力和无机材料。[论文索引](https://arxiv.org/abs/1706.08566) · [已读 SchNetPack 实现](https://github.com/atomistic-machine-learning/schnetpack/blob/master/src/schnetpack/representation/schnet.py)
- **2025–2026 · UMA 与 r²SCAN 微调。** 查 UMA 预印本元数据，读官方关于线性专家路由、任务 ID、DFT 标注条件的说明；核对 2026 年 10 月无机材料权重说明及其自旋限制。任何跨模型准确率比较都需先固定参考标注协议。仅据官方文档解释新权重覆盖范围。[论文索引](https://arxiv.org/abs/2506.23971) · [已读 UMA 文档](https://facebookresearch.github.io/fairchem/uma) · [已读 2026 年 10 月发布记录](https://github.com/facebookresearch/fairchem#october-2026)
- 查阅 MACE 的周期邻居构造和 Matbench Discovery 对 DFT 参考凸包的说明。晶胞最近像、有限差分与二元相图中的数值均为书中手算例。[MACE 邻域实现](https://github.com/ACEsuit/mace/blob/main/mace/data/neighborhood.py) · [Matbench Discovery 论文](https://doi.org/10.1038/s42256-025-01055-1)

### 4.8　AI4S：从数值求解到神经算子与天气模型

[正文](../chapters/ch62.html)

- **2021 · DeepONet。** 查原文元数据，读作者的 `deeponet_pde.py` 和 DeepXDE 实现，核对输入函数在传感点的采样与目标查询坐标的独立接口。正文把这一表示同现有 FNO 在固定空间域上的网格变换比较。[论文](https://doi.org/10.1038/s42256-021-00302-5) · [已读作者实现](https://github.com/lululxvi/deeponet)
- **2025–2026 · Aurora 与 WeatherNext Cyclones。** 读 Aurora 的模型卡，核对预训练与天气、空气污染、海浪等任务适配的区分。读 WeatherNext 的论文元数据、气旋专用模型及实时 HRES/归档输入用法。正文建议按气旋海盆、起点、预报时长和集合大小做滚动概率评价。未运行气象模型，未转述其业务预报数字。[Aurora 论文](https://doi.org/10.1038/s41586-025-09005-y) · [已读 Aurora 模型卡](https://github.com/microsoft/aurora) · [WeatherNext Cyclones 论文](https://doi.org/10.1038/s41586-026-10953-2) · [已读 WeatherNext 官方实现与输入指引](https://github.com/google-deepmind/weathernext)
- 按作者实现核对 GraphCast 从经纬网格编码、在多尺度网格传递消息、解码下一帧的路径，以及 GenCast 按成员历史和新噪声推进十二小时的过程。正文的热方程滚动与两天降水的 Brier 评分由教学脚本独立核算。[GraphCast 实现](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_graph/graphcast.py) · [GenCast 实现](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_gen/gencast.py)

### 4.9　具身智能：从控制到动作生成与 VLA

[正文](../chapters/ch63.html)

- 2026-11-29 查阅 [RT-1 作者实现](https://github.com/google-research/robotics_transformer) 的模型说明。图像经语言条件化和 TokenLearner 压缩后进入 Transformer，输出离散动作量。与既有的 ACT、Diffusion Policy 和 π₀ 放在同一动作接口演进中，区分视觉条件化和动作表示。[RT-1 论文（2022）](https://arxiv.org/abs/2212.06817)
- 查阅 [X-VLA（ICLR 2026）官方项目](https://github.com/2toinf/X-VLA)、LeRobot 的动作空间说明和模型实现。可学习的本体软提示有助于共享骨干，动作空间和归一化仍需与实际数据域配套。查阅 [LeRobot RTC 文档](https://github.com/huggingface/lerobot/blob/main/docs/source/rtc.mdx) 中的异步动作块、重叠引导和前缀条件。章节应用这些机制解释控制时延。桌面实验按同一任务时长比较不同动作执行步数。
- 对照 DAgger 的采集和重标注步骤、ACT 训练与执行的差别，以及 π₀ 官方实现的加噪路径与速度方向。桌面动作时钟、两条绕障轨迹和 SayCan 技能分数均是教材的数值例子。LIBERO 提供了按空间、物体与任务目标检验迁移的基准定义。[DAgger 论文](https://proceedings.mlr.press/v15/ross11a.html) · [ACT 作者实现](https://github.com/tonyzhaozh/act) · [π₀ 模型实现](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py) · [SayCan 项目](https://say-can.github.io/) · [LIBERO 基准](https://github.com/Lifelong-Robot-Learning/LIBERO)

### 4.10　Llama 架构解剖：从配置到计算路径

[正文](../chapters/ch56.html)

- 2026-11-29 查阅 [RMSNorm 作者项目（2019）](https://github.com/bzhangGo/rmsnorm) 与 [GQA（EMNLP 2023）出版方版本](https://aclanthology.org/2023.emnlp-main.298/)。用两元素向量检验归一化是否去均值，对照 32/8/1 组 K/V 的缓存和查询计算。
- 查阅 [Meta Llama 4 模型卡（2025）](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md) 的总参数、激活参数与早期图文融合。逐层结构和系统条件需要重新记账。通读 [ManifoldKV（ICML 2026）](https://proceedings.mlr.press/v306/datta26b.html) 全文的欧氏距离、超长上下文失效及窗口版本，区分压缩头数与剔除历史位置，保留结果所用的 Llama 3.1 检查点边界。

### 4.11　Qwen 架构解剖：稠密、MoE 与混合历史

[正文](../chapters/ch57.html)

- 2026-11-29 对照 [Switch Transformer（JMLR 2022）](https://jmlr.org/papers/v23/21-0998.html) 的团队实现指南中的 top-1 路由与本章 Qwen top-k。按激活路径估算运算，按全部专家估算权重，另计设备间通信。
- 查阅 [固定提交的 Qwen3.5/3.8 发布说明（2026）](https://github.com/QwenLM/Qwen3-Next/blob/2ea10dc725823bf7c3e21ce8557cbe15245132ae/README.md)。2 月版本给出早期图文融合、混合注意力和稀疏专家。8 月版本公开说明继承的架构基础及推理深度和历史思考保留配置。发布说明支持接口与架构族分析，未用其性能宣传推断不同具体检查点的效果。

### 4.12　RankMixer 架构解剖：固定重排与槽位参数

[正文](../chapters/ch58.html)

- 2026-11-29 查阅 [MLP-Mixer（NeurIPS 2021）作者代码](https://github.com/google-research/vision_transformer/blob/main/vit_jax/models_mixer.py)，以实际的转轴、可学习 token MLP、跨通道参数共享，与 RankMixer 的固定重排加逐槽位 FFN 对照。
- 查阅 [HSTU Ultra 的作者算子与配置（2026-11-24 固定提交）](https://github.com/facebookresearch/generative-recommenders/blob/8a4dd29eb587306f270ab9a26debbeaff35537ae/generative_recommenders/ops/hstu_ultra.py)，两种示例分别使用不带目标 token 的半局部因果注意力和带目标 token 的全因果注意力。[MLPerf v6.1（2026）](https://github.com/mlcommons/inference#mlperf-inference-v61-submission-deadline-july-31-2026) 的 DLRMv3 任务是另一个有公开输入口径的工作负载。章节用它明确序列和候选带来的请求差异，未将 RankMixer 的在线排序成绩与合成流量的吞吐相混。

### 4.13　GPT-2 架构解剖：从下一个词到逐步生成

[正文](../chapters/ch75.html)

- 2026-11-29 查阅 [初代 GPT（2018）作者存档](https://github.com/openai/finetune-transformer-lm) 中的 ROCStories 微调和既有 GPT-2 资料中的零样本文本续写。对照任务进入模型的位置、输出接口和共同自回归机制。
- 查阅 [gpt-oss（2025）模型卡](https://arxiv.org/abs/2508.10925) 的发布指针和 [官方 PyTorch 参考实现](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py) 中交替的局部／全局注意力与 GQA。通读 [FiX（ICML 2026）](https://proceedings.mlr.press/v306/li26dl.html) 全文中值向量逐通道遗忘与 RMSNorm 条件，区分位置是否可见和信息保留强度。没有从单层注意力可见范围推断整个模型能读取多远。

### 4.14　DeepSeek-V3 架构解剖：MLA、专家路由与 R1

[正文](../chapters/ch76.html)

- 2026-11-29 查阅 [DeepSeekMoE（2024）作者项目](https://github.com/deepseek-ai/DeepSeek-MoE) 和 [DeepSeek-V2（2024）技术报告索引与官方实现](https://github.com/deepseek-ai/DeepSeek-V2)。追踪细粒度专家、共享专家和 MLA 在 V3 之前的形态，与后来路由策略分开。
- 通读 [V3.2-Exp DSA 报告（2025）](https://github.com/deepseek-ai/DeepSeek-V3.2/blob/main/DeepSeek_V3_2.pdf) 方法与训练段，区分对历史做索引打分与在 top-k 上计算的主注意力。查阅 [FlashMLA 2026 更新日志和缓冲区接口](https://github.com/deepseek-ai/FlashMLA)，核查 V4.1 两种每 token 的量化缓存行及额外缓存限制。接口字段只支持指定内核的字节数，未用于推断整模型的显存或能力。

### 4.15　DLRM 架构解剖：稀疏字段与点积交互

[正文](../chapters/ch77.html)

- 2026-11-29 查阅 [FM（ICDM 2010）作者实现和引用](https://github.com/srendle/libfm)，比较给二阶交互求和的 FM 与保留交互列表供顶部 MLP 读取的 DLRM。核对 [DCN V2（The Web Conference 2021）官方交叉层实现](https://github.com/tensorflow/recommenders/blob/main/tensorflow_recommenders/layers/feature_interaction/dcn.py) 和 [DLRM-DCN 参考任务](https://github.com/mlcommons/inference/tree/master/recommendation/dlrm_v2/pytorch) 的多热 Criteo 输入。
- 查阅 [MLPerf v6.1（2026）任务表](https://github.com/mlcommons/inference#mlperf-inference-v61-submission-deadline-july-31-2026) 和 [DLRMv3 参考实现](https://github.com/mlcommons/inference/tree/3fbc329939999c13d0a7b5e67fb2092287e06047/recommendation/dlrm_v3)，核查 HSTU 的用户历史与候选请求。用单行曝光和一次含多候选的请求比较系统计量单位。官方 DLRMv3 工作负载使用合成数据，章内没有将其当成实际线上效果。

### 4.16　SASRec 架构解剖：因果行为序列与候选排序

[正文](../chapters/ch78.html)

- 2026-11-29 查阅 [GRU4Rec（ICLR 2016）作者实现](https://github.com/hidasib/GRU4Rec) 和 [HSTU（ICML 2024）作者项目的基线配置](https://github.com/facebookresearch/generative-recommenders)。GRU 的循环状态与因果注意力都可以用来预测下一物品。HSTU 作者公布的 SASRec 基线将原版的二元交叉熵换成 sampled softmax。比较表中的编码器时还需对齐训练负例与评测候选。[作者对实验表的说明](https://github.com/facebookresearch/generative-recommenders/blob/8a4dd29eb587306f270ab9a26debbeaff35537ae/README.md#L79)
- 通读 [Negative Sampling From the Ground Up（ICML 2026）](https://proceedings.mlr.press/v306/wang26db.html) 中部分正例不可见时的采样重加权，以及 [HG-Rec（ICML 2026）](https://proceedings.mlr.press/v306/zhang26ht.html) 的分层码本、编码器–解码器和束搜索。前者是图推荐的采样目标分析，后者直接改变候选的表示与生成；两者各自对应本章不同的操作。另核对 [MLPerf v6.1 DLRMv3 时序规则](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) 的顺序访问与状态处理约定，未混用规则中面向不同场景的候选数量。

## 第 5 篇　学习与改进机制

核对日期为 2026-11-29。技术报告与出版社 PDF 按所列章节核对，官方实现用于验证实际更新行为。部分历史论文的出版社和 arXiv 页面在工作环境返回 HTTP 403，下文标明用来交叉查证的官方实现或文档。正文中的邮件、发票、训练配置和分工数字是教学示例，未运行论文规模实验。

### 5.1　学习与改进：反馈信号 × 更新机制

[正文](../chapters/learning-feedback.html)

- Williams（1992）的 REINFORCE 以采样动作的对数概率梯度乘回报。核对了 PyTorch 官方示例中的 `log_prob`、折扣回报和 `backward` 调用；论文全文未取得。Opsahl-Ong 等（EMNLP 2024）的联合提示优化由论文同一项目的 MIPROv2 官方文档与实现核对，包括示范筛选、逐模块指令提议和贝叶斯搜索。两者用来区分反馈信息与实际更新对象。[Williams 论文](https://doi.org/10.1007/BF00992696) · [PyTorch 示例](https://github.com/pytorch/examples/blob/main/reinforcement_learning/reinforce.py) · [MIPRO 论文](https://arxiv.org/abs/2406.11695) · [MIPROv2 官方文档](https://github.com/stanfordnlp/dspy/blob/main/docs/docs/api/optimizers/MIPROv2.md)
- Goel 等（ICML 2026）为研究计划建立任务特定评分条目，用初始策略的冻结副本评分，再把达标比例和格式惩罚转为奖励。核对 PMLR PDF §2、§3.2 和 §6。研究用途的正文示范选取机器学习实验设计；作者用专家偏好衡量计划质量，未逐项执行计划以证明科研结果。[论文](https://proceedings.mlr.press/v306/goel26b.html) · [出版社 PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/goel26b/goel26b.pdf)

### 5.2　梯度：模型怎样从一次错误中更新参数

[正文](../chapters/ch25.html)

- Kingma 和 Ba（ICLR 2015）的 Adam 由 PyTorch 官方 `adam.py` 查验一、二阶矩、偏差校正以及按元素缩放。Liu 等（2025）的 Moonlight 官方技术说明核对了权重衰减、调整更新量级和参数分组，PyTorch Muon 源码核对了矩阵参数限制、动量和 Newton–Schulz 变换。正文沿着同一梯度在不同历史或矩阵更新下如何走出不同步子展开，未转述效率倍数。[Adam 论文](https://arxiv.org/abs/1412.6980) · [Adam 源码](https://github.com/pytorch/pytorch/blob/main/torch/optim/adam.py) · [Moonlight 技术说明](https://github.com/MoonshotAI/Moonlight) · [Muon 源码](https://github.com/pytorch/pytorch/blob/main/torch/optim/_muon.py)
- Crawshaw 等（ICML 2026）的 PMLR PDF §5 和图 3 展示了 GPT2-Small/FineWeb 与 GPT2-Large/SlimPajama 上的学习率扫描。论文的某些 Momo 变体在给定预算下出现较宽的低验证损失区间，正文没有把这个观察外推到其他体系。[论文](https://proceedings.mlr.press/v306/crawshaw26a.html) · [出版社 PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/crawshaw26a/crawshaw26a.pdf)

### 5.3　知识如何写进参数

[正文](../chapters/ch26.html)

- 用 ROME 作者 README 核对章内已有的因果定位与秩一编辑。阅读 Cheng 等（2026）的 Engram 官方报告 §2.2–2.3 与 §4，核对词表归一化、多头后缀哈希、可学习的嵌入、上下文门控和短程深度因果卷积。报告在其模型系列和预算内比较分配方案。固定后缀、改变上文，是正文为拆解读取机制设计的反事实示例，没有当作原论文的编辑实验。[ROME 作者仓库](https://github.com/kmeng01/rome) · [Engram 官方报告 PDF](https://github.com/deepseek-ai/Engram/blob/main/Engram_paper.pdf)

### 5.4　从大脑到行动：强化学习

[强化学习](../chapters/ch27.html) · [多轮 Agent 训练、主代理与子代理](../chapters/ch89.html#training)

- Watkins 和 Dayan（1992）的 Q-learning 由 Gymnasium 官方入门源码核对：表格时序差分对终止状态不做后继估计。正文用一条能算清的终止转移与策略梯度对照。论文全文未取得。Kimi K2.5 官方技术报告（2026）§3 核对 PARL 的可训练主代理、冻结子代理、辅助奖励退火和关键步的定义。关键步是调度与资源约束的一种代理度量，章内示例同时计算子代理的总步数。[Q-learning 论文](https://doi.org/10.1007/BF00992698) · [Gymnasium 文档源码](https://github.com/Farama-Foundation/Gymnasium/blob/main/docs/introduction/train_agent.md) · [Kimi K2.5 技术报告](https://github.com/MoonshotAI/Kimi-K2.5/blob/master/tech_report.pdf)

### 5.5　实验搜索与候选接受规则

[实验搜索与接受规则](../chapters/learning-autoresearch.html) · [自动研究案例](../chapters/ch89.html#improving)

- Bergstra 和 Bengio（2012）的随机搜索由 scikit-learn 官方 `RandomizedSearchCV` 实现与网格搜索指南核对，经典论文全文未取得。Karpathy 的固定版本实验协议确认保留验证指标改善的候选。The AI Scientist-v2（2025）的作者 README 确认由实验管理器逐步推进树搜索，论文全文未取得；正文采用分支记录和实验可比较性的例子，没有引用论文成绩或计算总量。[经典论文](https://jmlr.org/papers/v13/bergstra12a.html) · [scikit-learn 官方指南](https://github.com/scikit-learn/scikit-learn/blob/main/doc/modules/grid_search.rst) · [autoresearch 固定版本](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md) · [AI Scientist-v2 作者仓库](https://github.com/SakanaAI/AI-Scientist-v2)
- DeltaEvolve（ICML 2026）正式论文 §4–5 区分父子节点之间的改动提要、结构化细节和完整代码，比较按需读取历史的不同方式。验证覆盖公开数学与算法基准。正文借它说明提议如何使用实验历史，并把关于改动收益的假说和已测结果分别交代。[论文](https://proceedings.mlr.press/v306/jiang26g.html) · [出版社 PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/jiang26g/jiang26g.pdf)

### 5.6　反思与演化：GEPA 怎样利用执行反馈

[正文](../chapters/learning-gepa.html)

- Deb 等（2002）的 NSGA-II 由 pymoo 官方 `nsga2.py` 查验非支配排序与拥挤度。Zhou 等（ICLR 2023）的 APE 由作者仓库查验生成、过滤和评分选取指令的接口。GEPA 固定版本文档提供按实例评价和反思轨迹的依据。GEPA 开发团队 2026-02-18 发布的 `optimize_anything` API 以官方 README 发布记录和源码的 `Evaluator` 接口核对，确认分数与反馈字典、批量和按实例评估均有定义。正文比较变化提议与候选选择的机制，没有照搬发布页中的性能数字。[NSGA-II 论文](https://doi.org/10.1109/4235.996017) · [pymoo 官方实现](https://github.com/anyoptimization/pymoo/blob/main/pymoo/algorithms/moo/nsga2.py) · [APE 作者仓库](https://github.com/keirp/automatic_prompt_engineer) · [GEPA 固定版本文档](https://github.com/gepa-ai/gepa/blob/ce5b0d6e3d6af6c6dbec6de2c54536bbb961d309/docs/docs/index.md) · [GEPA API 源码](https://github.com/gepa-ai/gepa/blob/main/src/gepa/optimize_anything.py)

### 5.7　嵌套的学习系统：外层选择，内层训练

[嵌套优化](../chapters/learning-nested.html) · [AlphaEvolve 案例](../chapters/ch89.html#improving)

- Li 等（2018）的 Hyperband 与后续 ASHA（MLSys 2020）用于说明不同起始资源档位、分轮淘汰及异步晋级。读取 Ray 官方 `AsyncHyperBandScheduler` 源码核对异步调度逻辑，经典论文全文未取得。AlphaEvolve（2025 技术报告，官方仓库持续更新）的 `omega` 案例说明候选程序、梯度优化与有理数核验可同时出现，已读取官方 README 对三份材料的说明，正文未引述数学边界数值。[Hyperband 论文](https://jmlr.org/papers/v18/16-558.html) · [ASHA 论文](https://arxiv.org/abs/1810.05934) · [Ray 官方实现](https://github.com/ray-project/ray/blob/master/python/ray/tune/schedulers/async_hyperband.py) · [AlphaEvolve 官方案例](https://github.com/google-deepmind/alphaevolve)
- Jiang 等（ICML 2026）正式论文 §3、§5 讨论 MoE 模型按参数组缩放初始化与学习率，以及比较宽度、深度和专家尺寸变化下的超参数迁移。该证据来自论文所测模型系列。正文用来解释小模型代理实验经尺寸修正后何时有参考价值。[论文](https://proceedings.mlr.press/v306/jiang26a.html) · [出版社 PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/jiang26a/jiang26a.pdf)

### 5.8　反馈失效时：指标、过拟合与改进成本

[正文](../chapters/learning-validation.html)

- Cawley 和 Talbot（2010）沿用章内原引用；scikit-learn 官方嵌套交叉验证示例核对内层选参、外层估计选择流程的做法。LiveBench（ICLR 2025）项目官方 README 说明自动评分与更新设计，官方更新记录确认 2026-01-08 增加积分数学题与连续事件数据分析题。正文据此区分评估流程的外层保留数据与公开基准的迭代版本，未复跑排行榜或推断模型训练数据。[Cawley 与 Talbot 论文](https://jmlr.org/papers/v11/cawley10a.html) · [scikit-learn 官方示例](https://github.com/scikit-learn/scikit-learn/blob/main/examples/model_selection/plot_nested_cross_validation_iris.py) · [LiveBench 论文](https://arxiv.org/abs/2406.19314) · [官方文档](https://github.com/LiveBench/LiveBench) · [版本记录](https://github.com/LiveBench/LiveBench/blob/main/changelog.md)
- Akhtar 等（ICML 2026）的正式论文 §2.1、§5.4 将领先模型是否仍可统计区分、是否达到经验上限作为关键判断。正文把它与测试集独立性并列，使用接近上限的邮件成绩举例；论文 §6 指出排行榜自报与更新不齐等限制。[论文](https://proceedings.mlr.press/v306/akhtar26a.html) · [出版社 PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/akhtar26a/akhtar26a.pdf)

## 第 7 篇　学习目标与损失函数

检索与核对日期为 2026-11-29。会议论文以 PMLR 正式论文 PDF 为据，软件或发行内容依据作者仓库与明确版本。所列论文和实现分别核对具体段落或代码。


### 7.1　学习目标：从任务到一个可优化的数

[正文](../chapters/ch64.html)

- Gneiting 与 Raftery 的正文原有引用涵盖严格恰当性，Brier 分解由展开平方独立复核。通读 ICML 2026 论文第 2–4 节，区分严格恰当性、下游曲率与倾向估计的识别和重叠条件。 [Tailoring Strictly Proper Scoring Rules for Downstream Tasks: An Application to Causal Inference](https://proceedings.mlr.press/v306/plaud26a.html)

### 7.2　分类目标：交叉熵、KL 与不平衡

[正文](../chapters/ch65.html)

- 核对 LDAM 作者 losses.py 中真实类 margin、频数四次根公式与 README 的 deferred re-weighting；核读 ICML 2025 论文 §4.1、式 (4)–(5)，验证在目标中直接归一化与共享映射的顺序性质。 补读 Benger 与 Ligett ICML 2026 论文，核对按组校准分数经过阈值后与决策充分性之间的区别，核对有限分数与随机决策条件。 [Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss](https://github.com/kaidic/LDAM-DRW) [Improving Multi-Class Calibration through Normalization-Aware Isotonic Techniques](https://proceedings.mlr.press/v267/arad25a.html) [Fair Decisions from Calibrated Scores: Achieving Optimal Classification While Satisfying Sufficiency](https://proceedings.mlr.press/v306/benger26a.html)

### 7.3　回归目标：均值、中位数、分位数与不确定性

[正文](../chapters/ch66.html)

- 从原有 Koenker–Bassett 分位数风险推导单侧导数、经验最优区间。核读 TimesFM 3.0 官方 2026 年 8 月发布记录及量化输出代码示例。发布材料只用于公开推理能力、分位数轴和协变量接口，未外推训练损失或联合分布。 [TimesFM 3.0](https://github.com/google-research/timesfm)

### 7.4　结构化输出：掩码、重叠与物理约束

[正文](../chapters/ch67.html)

- 核读 MONAI 实现中的 α、β、平滑和 batch 聚合，独立核算像素算例。核读 ICML 2025 PITA 全文摘要、问题构造、对齐方法及长程滚动实验；限于一般时变场和监督设计。 补读 ResPINNs 正文 §3.2–3.3，核对逐层残差修正、总梯度与单项约束梯度的区分，限于已知时变场中一般 PINN 的损失与误差诊断。 [Tversky Loss Function for Image Segmentation Using 3D Fully Convolutional Deep Networks](https://github.com/Project-MONAI/MONAI/blob/dev/monai/losses/tversky.py) [Physics-informed Temporal Alignment for Auto-regressive PDE Foundation Models](https://proceedings.mlr.press/v267/zhu25w.html) [Physics-Informed Residual Flows](https://proceedings.mlr.press/v306/abijuru26a.html)

### 7.5　排序目标：点、对与候选列表

[正文](../chapters/ch68.html)

- 核对 LightGBM 排序目标实现的增益差、折扣差和 IDCG 归一化。通读 ICML 2026 Wang 等第 3–5 节，核对梯度等价限定条件、无偏与有偏观测以及正边观测模型。 [From RankNet to LambdaRank to LambdaMART: An Overview](https://github.com/microsoft/LightGBM/blob/master/src/objective/rank_objective.hpp) [Negative Sampling From the Ground Up: A Redesign for Recommendations](https://proceedings.mlr.press/v306/wang26db.html)

### 7.6　对比目标：InfoNCE、CLIP 与正负样本

[正文](../chapters/ch69.html)

- 阅读此前 CLIP 全文及 Google big_vision SigLIP 实现的逐对 sigmoid、缩放与偏置；核读 SigLIP 2 官方训练方案摘要与文献元数据，没有从整套训练方案结果外推任一损失的独立作用。 补读 BayesNCL 正文 §§3–5，核对非负特征、Bernoulli 门控和实验范围，区分配对标签与相似度内的维度选择。 [Sigmoid Loss for Language Image Pre-Training](https://github.com/google-research/big_vision/blob/main/big_vision/trainers/proj/image_text/siglip.py) [SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features](https://github.com/google-research/big_vision/blob/main/big_vision/configs/proj/image_text/README_siglip2.md) [Bayesian Gated Non-Negative Contrastive Learning](https://proceedings.mlr.press/v306/cui26k.html)

### 7.7　序列目标：下一 token、掩码与码长

[正文](../chapters/ch70.html)

- 核读 Transformers 维护方说明及 4.57.3 loss_utils.py，验证右移、忽略项、sum 与窗口分母；核读 TRL v0.29.1 数据整理器源码和 2026 年 3 月版本标签，区分损失掩码与 attention 边界；核读 ICML 2026 多语 UTF-8 实验，保留具体模型与协议限制。 [Fixing Gradient Accumulation](https://huggingface.co/blog/gradient_accumulation) [TRL v0.29.1: sft_trainer.py](https://github.com/huggingface/trl/blob/v0.29.1/trl/trainer/sft_trainer.py) [Beyond Perplexity: UTF-8 Validity in Byte-aware Language Models](https://proceedings.mlr.press/v306/moon26a.html)

### 7.8　潜变量与对抗：ELBO、KL 和 GAN 目标

[正文](../chapters/ch71.html)

- 核读 Cremer 等正文和图 1，核对冻结生成模型时推断误差的两段分解及近似求解限制。核读 DMVAE 论文的分布匹配问题和两阶段评价，区分逐样本后验约束与整体潜分布。 [Inference Suboptimality in Variational Autoencoders](https://proceedings.mlr.press/v80/cremer18a.html) [Distribution Matching Variational AutoEncoder](https://proceedings.mlr.press/v306/ye26o.html)

### 7.9　扩散与流：预测对象、时间采样与加权

[正文](../chapters/ch72.html)

- 阅读 [Improved DDPM](https://proceedings.mlr.press/v139/nichol21a.html) §3.3 和公式 (17)，核对分时刻变分界、二阶矩和历史值估计。
- [MeanFlow](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6d13e085b79d454da5910e4ca82a3d9d-Abstract-Conference.html) 会议版 §4.1 式 (3)–(12)、算法 1–2 与[作者代码](https://github.com/Gsunshine/meanflow/blob/d70cb55d298ee03c53bf6da67bec281082e4e2d9/meanflow.py)互校。[2.20.5](../chapters/ch47.html#section-2-20-5) 用独立高斯配对推导采样例子，[7.9.6](../chapters/ch72.html#section-7-9-6) 用可手算的函数检查 JVP 和停止梯度。对照 §4.2、表 1a、1b、2、4，区分 B/4 的时间与方向消融、XL/2 的带引导结果和 VAE 解码成本。
- 对照 [iMF](https://arxiv.org/abs/2512.02012v2) 式 (9)–(12)、算法 1 和表 3，区分把修正项移到预测侧与用模型估计 JVP 方向。对照 [pMF](https://arxiv.org/abs/2601.22158v3) §4.3–4.4、表 2、6，核对图像输出、速度损失和低噪声时的感知损失。

### 7.10　奖励与偏好：策略、价值、PPO 和 DPO

[正文](../chapters/ch73.html)

- 从策略概率归一化复算状态基线期望为零。核读 DAPO 发布、veRL 目标代码和 Dr. GRPO 作者论文说明，区分裁剪、token 归约和组内标准化。该章保留 2025 年一手证据，未把这些训练变体泛化为对任意环境都无偏。 补读 Noise-corrected GRPO 正文 §§4–5，核对正负奖励翻转、可识别性和理论与估计条件，区别奖励测量噪声与归约偏向。 [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://github.com/BytedTsinghua-SIA/DAPO) [Understanding R1-Zero-Like Training: A Critical Perspective](https://github.com/sail-sg/understand-r1-zero) [Noise-corrected GRPO: From Noisy Rewards to Unbiased Gradients](https://proceedings.mlr.press/v306/mansouri26a.html)

### 7.11　复合目标：权重、梯度冲突与目标检验

[正文](../chapters/ch74.html)

- 核读 GradNorm 原文共享参数梯度和相对训练速率定义，区分原有 PCGrad。核读 Efroni 等问题定义及共同解条件；不把其假设下的结论推广到一般 Pareto 权衡。 补读 MOPO 正文第 2–4 节，核对主目标、次目标下界、各目标成对偏好及参考策略 KL，未外推离线约束能保证部署表现。 [GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks](https://proceedings.mlr.press/v80/chen18a.html) [Aligned Multi Objective Optimization](https://proceedings.mlr.press/v267/efroni25a.html) [Multi-Objective Preference Optimization: Improving Human Alignment of Generative Models](https://proceedings.mlr.press/v306/agnihotri26a.html)
