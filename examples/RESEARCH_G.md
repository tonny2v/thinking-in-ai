# 第 7 篇逐章研究核对

核对日期为 2026 年 11 月 29 日。全篇先从通用评测协议、测试构造和指标讲起，再用推荐、生成评测和上线实验检验这些原则。调研沿三条线追溯证据。哪种数据让问题可以估计，指标和抽样单位决定了估计的是什么，结论又能搬到怎样的新环境。

以下标明读到的材料。PMLR 的公开网页在本环境受限，所列 2025–2026 年 ICML 论文通过 PMLR 官方仓库的出版版 PDF 阅读。经典材料有的通过作者实现、作者说明和论文书目核对，条目中逐一注明。八天曝光、通知盲评和七日留存全部来自书中的教学构造。论文中的结果保留其原有研究条件。

## 7.1　一次评测要回答什么

[正文](../chapters/ch85.html)

- HELM 把评测定义为场景与多项指标的组合，说明在共同设置下比较基线的意义。NIST AI RMF 把使用情境、测量和持续监测放在同一个风险管理过程中。正文以两座站的手算引出目标人群、样本单位、基线、指标和决策门槛。[HELM 论文及评测协议](https://arxiv.org/abs/2211.09110) · [NIST AI RMF 1.0](https://doi.org/10.6028/NIST.AI.100-1)

## 7.2　怎样构造一场真正的测试

[正文](../chapters/ch80.html)

- **2018–2022 · 切分对象要对应预测发生的时点。** Bergmeir 等关于自回归任务的交叉验证结论有误差等条件。作者维护的 `tsCV` 实现沿滚动起点，用给定起点前的序列拟合，并按预测步长记录误差。Wild-Time 作者仓库为真实时间漂移区分一次性外推与持续适应。WILDS 数据加载器的 Camelyon17 按中心保留独立测试医院，是按机构变化评估迁移的例子。书中用站点记录说明切点、标签和特征分别在何时可用。推荐例的三种切分见 7.6。[Bergmeir 等论文索引](https://doi.org/10.1016/j.csda.2017.11.003) · [已读 tsCV 实现](https://github.com/robjhyndman/forecast/blob/master/R/tscv.R) · [已读 Wild-Time 说明](https://github.com/huaxiuyao/Wild-Time) · [已读 WILDS 测试中心划分](https://github.com/p-lambda/wilds/blob/main/wilds/datasets/camelyon17_dataset.py)
- **2025 · 基准污染和分布变化各自需要检验。** Koçyiğit 等从共同检查点分支，向不同预训练分支注入机器翻译测试材料，分开比较源句、译文以及完整成对样本，并控制注入时间和重复次数。完整配对重叠在论文设置中明显推高 BLEU。LiveCodeBench 作者实现记录每道题的发布时间，支持限定日期窗口与固定 release。发布晚于训练截点可以减少原题重叠机会，同题转述、相似模板与后续训练仍须单独核对。新的题即使从未出现在训练中，难度和题型的构成也可能变化。比较分数时分别保存模型检查点、题目版本、时间窗口和评分脚本。[Koçyiğit 等出版版，§3–5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kocyigit25a/kocyigit25a.pdf) · [已读 LiveCodeBench 发布说明、日期参数和勘误](https://github.com/LiveCodeBench/LiveCodeBench)
- **2025 · GIFT-Eval 的时序提交口径。** 读 8 月 5 日和 25 日的维护记录及排行榜字段定义。历史训练窗口与测试窗口无重叠时，使用维护者提供的历史训练划分不算测试集泄漏。标为 zero-shot 还要求没有用过任何 GIFT-Eval 数据集的训练划分。应分别记录评测窗口和已有权重的训练履历。[技术报告索引](https://arxiv.org/abs/2410.10393) · [已读维护记录与提交协议](https://github.com/SalesforceAIResearch/gift-eval#update-log)

## 7.3　从单个分数到错误的分布

[正文](../chapters/ch81.html)

- **2007–2021 · 分组保留被平均掉的条件。** 对二元 Brier 损失，真实点击概率为 `q` 时，预测 `p` 的期望平方损失为 `q(1−q)+(p−q)²`。总体误差按目标人群比例合成，只有组内评测风险稳定时，才能复用旧组均值。Group DRO 作者代码说明同时报告平均和最差组表现，并指出过参数化模型可以把训练组拟合得很好，最差组泛化仍依赖正则与验证。通用章节给出组内误差和最差组误差的读法。7.6 保留曝光数和组成权重。把 50% 调到 90% 的结果是固定两个组内均值的情景运算。若新用户看到的商品或点击机制也变化，重算前需要新组内数据。[Gneiting 与 Raftery 论文索引](https://doi.org/10.1198/016214506000001437) · [已读 Group DRO 作者说明](https://github.com/kohpangwei/group_DRO) · [WILDS 出版方书目摘要](https://github.com/mlresearch/v139/blob/gh-pages/_posts/2021-07-01-koh21a.md)
- **2017 · 校准的图与定义。** Guo 等用可靠性图把预测置信度和观察到的正确率放在同一尺度上，比较温度缩放等校准方法。7.3 用两组同为 0.8 的预测说明总体校准如何掩盖相反的组内误差。7.6 用新老用户的点击率做同样的比较。[Guo 等论文索引](https://proceedings.mlr.press/v70/guo17a.html) · [作者实现](https://github.com/gpleiss/temperature_scaling)
- **2019–2026 · 平均损失、分组校准和变化范围是三个问题。** Ovadia 等的作者说明区分分类准确率与预测不确定性，并以分布偏移检查校准迁移。Wong 等 §3.1–3.2 进一步把硬路由 MoE 的条件写成“选中哪位专家、该专家报了什么概率”。给定这两个量的标签分布保持稳定时，仅改变路由份额仍可保留校准。§4 指出软路由可能把不同的专家组合折成同一最终分数，单个专家的校准约束也未必保证组合结果校准。书中的应用例对同样报 0.75 的新老用户分别数点击与曝光。两组各有相反偏差时，总体可以看似校准。图表应给出每个桶的样本数。[已读 Google 作者说明及温度缩放口径](https://github.com/google-research/google-research/tree/master/uq_benchmark_2019) · [Wong 等出版版，§3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wong26a/wong26a.pdf)

## 7.4　两个模型差一点，值得相信吗

[正文](../chapters/ch82.html)

- **1979–2021 · 按证据的生成单位重采样。** Efron 的 bootstrap 以经验分布模拟重复抽样。Koehn 的配对翻译评测基于相同测试句重抽两套系统输出。Agarwal 等的 rliable 源码说明在强化学习基准按任务分层、从运行种子取样。它在本章的作用是说明同一个词“bootstrap”可以对应不同抽样单位。7.4 先用站点卡片解释同一对象配对。7.6 把两个模型对同一用户四条曝光的误差先各自平均再相减，重抽整位用户及两套模型配对评分。若一个用户的四条记录共享偏好，按行重抽会把这一相关性丢掉。每组少量样本的百分位区间应称为近似，遇到跨用户的活动冲击应重新检查日、市场等单位是否共同变化。[Efron 论文索引](https://doi.org/10.1214/aos/1176344552) · [Koehn 论文索引](https://aclanthology.org/W04-3250/) · [已读 rliable 作者说明与示例](https://github.com/google-research/rliable)
- **2015、2025 · 固定测试集和固定实验群体的两种复用。** Dwork 等提出 Reusable Holdout 讨论根据多次测试反馈反复挑选候选时的适应性。配对区间用于两套事先固定的模型，同一份测试集还用于选模型时，要保留未依赖这些比较结果的确认样本，或事先为多重比较控制错误率。另一个区分来自 Brennan 等 ICML 2025 全文。固定一批入组对象时，随机分配引起的设计不确定性与从更大人群随机抽样引起的抽样不确定性分别有自己的随机机制。因此 7.6 的用户 bootstrap 和 7.8 的随机分流检验使用各自的随机机制。[Dwork 等论文索引，核对题名及问题设定](https://arxiv.org/abs/1506.02629) · [Brennan 等出版版，摘要与 §1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/brennan25a/brennan25a.pdf)

## 7.5　推荐评测：旧日志能告诉我们什么

[正文](../chapters/ch79.html)

- **2015–2016 · 从曝光概率还原即时反馈。** Swaminathan 与 Joachims 的 ICML 2015 摘要把倾向校正与估计方差同时列为日志学习问题。Schnabel 等的 ICML 2016 正文把推荐商品当作处理，明确说明暴露过程影响可见反馈。书中可把 27 次小众点击的两种分母并列。27/41 表示旧策略已经展示小众商品的子集，(24×2＋3×4)/112 表示对全部 112 次请求均选小众时的 IPS 估计。[PMLR 2015 书目与摘要](https://github.com/mlresearch/v37/blob/gh-pages/_posts/2015-06-01-swaminathan15.md) · [Schnabel 等论文](https://proceedings.mlr.press/v48/schnabel16.html)
- **2011/2014 · 双重稳健估计。** 从后续开源库 Open Bandit Pipeline 的实现核对两步。先按新策略对所有动作的预测反馈取平均，再对实际展示动作的观测减预测差值乘以新旧策略概率比。对确定性地推荐小众，单行就是“小众点击预测＋实际选到小众时的点击残差／旧小众概率”。对一个固定新策略，在一致性、给定决策前上下文可交换性、正支持以及辅助估计和抽样条件下，正确的旧策略概率或正确的反馈条件均值都可消去相应的偏差。用本批评价标签训练反馈模型时要处理过拟合，例子可以事先固定预测，正式实验可用样本拆分或交叉拟合。[Dudík 等 2011 论文索引](https://arxiv.org/abs/1103.4601) · [已读 OBP 的 DoublyRobust 实现](https://github.com/st-tech/zr-obp/blob/master/obp/ope/estimators.py)
- **2020 · 截断和收缩。** Su 等的出版全文第 1 节指出，大权重可使双重稳健估计在有限样本中仍有较高方差。论文用均方误差上界选择如何缩减权重，比较截断与收缩。章节只演示权重诊断，未把这种方法的基准结果搬入合成日志。[已读出版全文](https://raw.githubusercontent.com/mlresearch/v119/gh-pages/su20a/su20a.pdf)
- **2025 · 权重尾部为什么值得检查。** Behnamnia 等在 §2 与 §5.1 讨论重尾加权奖励，比较 LSE 非线性估计与普通 IPS。其估计误差界依赖相应矩条件。对本书的 0/1 点击，哪怕奖励有界，极小的旧策略概率依然能产生很大的权重。可以报告命中数、最大权重和有效样本量 `(Σw)²/Σw²`，再展示权重截断后估计变化。由于匹配概率变小，几行记录就可能带动总分。缺少某类展示的正概率时，需要新增可信探索、修改目标策略覆盖范围，或在明确的额外假设下给出界。[Behnamnia 等出版版，§2、§5.1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/behnamnia25a/behnamnia25a.pdf)

## 7.6　推荐评测：从切分到比较方案

[正文](../chapters/ch86.html)

- 同一份日志用分组和时间切分区分待预测的用户与未来日期。按第 4 天切开时，预测已见和未见用户的 Brier 分别为 0.2500 与 0.3097。评测时先确认入样前有无历史与训练截点实际能见到谁的区别。[切分脚本](part_g/splits.py)
- **固定目标人群时的分层复算。** 预先把九成新用户定为目标构成，每轮在两组内分别有放回抽满原组人数，再用 0.1 与 0.9 合并组内均值。每人恰有四次曝光，所以此构造中曝光权重也可用用户权重表达。上述区间对给定人群构成、固定模型和组内评价口径成立。若构成比例也需估计，应一并传播它的抽样波动。[教材的重采样实现](part_g/paired.py)

## 7.7　没有唯一答案，生成模型怎么评

[正文](../chapters/ch83.html)

- **2021–2025 · 功能测试、偏好和裁判分别产出什么。** HumanEval 用任务测试衡量功能正确性，EvalPlus 项目勘误记录测试和参考实现都曾修正。采用整题通过率时，共同通过了多少用例与有多少候选通过整题使用不同分母。JudgeBench 作者数据提供来自同一生成模型的一正一误回答对，并记录题源和检查方式。LiveBench 通过更新题目降低潜在污染，说明列出客观真值评分与某些发布版本公开范围。书中的通知题先保留事实错误，再做成对换序。用代码、数学的客观题核查裁判识别错误的能力后，评估通知可读性还应在目标任务收人类判断。[HumanEval 论文索引](https://arxiv.org/abs/2107.03374) · [已读 EvalPlus 勘误和版本记录](https://github.com/evalplus/evalplus) · [已读 JudgeBench 数据格式和运行方式](https://github.com/ScalerLab/JudgeBench) · [已读 LiveBench 版本和真值评分说明](https://github.com/LiveBench/LiveBench)
- **2026 · 校准裁判的错误率。** Lee 等 §3–5 对二值正确性写出观测裁判通过率的分解。若裁判灵敏度是 `s`、特异度是 `t`、人类复核后真实通过率为 `q`，裁判通过率是 `r=sq+(1−t)(1−q)`。在代表性人工校准及误差率可迁移的条件下，可用 `(r+t−1)/(s+t−1)` 反推。分母接近零会放大抽样误差，增加模型裁判票数也无法消除小型人工校准集的误差。该式针对二值标签，需要处理一致的人工标注口径。通知题中的平局和顺序分歧须保留各项口径。Dubois 等 §3.5 将篇幅差作为成对判断的建模变量；教材原文与扩写版各做双向顺序，是一个可复算的受控对照。Cao 等的代码基准立场论文从测试覆盖、基准构造和版本发布讨论可复现性。[Lee 等出版版，式 3–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26bl/lee26bl.pdf) · [Dubois 等出版版，§3.5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/dubois26a/dubois26a.pdf) · [Cao 等出版版，§3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cao26ag/cao26ag.pdf)

## 7.8　从预测到干预：上线真的改善了结果吗

[正文](../chapters/ch84.html)

- **1974–2017 · 先把分流、零点和分母写出来。** 试验关注同一批人的两种潜在结果之差。分流日记为零，每个组只用已完整观察的 D7 窗口，到期再按原始入组名单计分，覆盖无回访者。对教材 16 人的固定名单，尖锐零假设把每个人的结果在所有允许分配中固定下来。枚举 8 对 8 的分配可以复算检验，但弱零假设只约束平均效应，个体仍可互有增减。报告这是对尖锐零假设的双侧检验。[Rubin 论文索引](https://doi.org/10.1037/h0037350) · [Kohavi 等在线实验论文索引](https://doi.org/10.1007/s10618-008-0114-1) · [Athey 与 Imbens 教材作者稿索引](https://arxiv.org/abs/1607.00698)
- **2017–2021 · 多次看板和随机化是不同设计问题。** Johari 等在线实验研究讨论持续查看的错误率。Howard 等的作者参考实现包含全时间覆盖的置信序列和平均处理效应演示。固定天数检验用于预先约定一次看结果。若必须多次查看，可以事先分配各次错误率，用并集界控制误报。若要随到随看，可使用在其数据、分配条件下有时间一致覆盖保证的方法，并处理 D7 标签到期。一个 5% 的固定终点区间每次都看，任何一次越界就停时，没有同样的整体假阳性保证。[Johari 等 KDD 书目在 Wen 等 PDF 参考文献中已核对](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wen26i/wen26i.pdf) · [已读 ConfSeq 官方实现、ATE 演示入口及论文书目](https://github.com/gostevehoward/confseq)
- **2026 · 在线设计的干扰和离线支持范围。** Wen 等讨论实验单位逐步到达时怎样决定每次分配，动态场景还有跨时间影响，其设计准则控制指定模型失配范围内的最坏估计误差。它解决分配设计，持续查看的推断需单独构造。Wang 等 §2–4 允许一个用户的结果取决于邻居的分配。基于图的暴露映射和光滑性等假设，用线性规划在历史缺乏重叠的区域界定策略价值。书中的例子可用共享库存解释干扰。当一位新组用户占用了对照组原可见库存，单用户分流对照无法直接解释为全站切换效果。此时可按相对独立的市场分组设计，报告剩余跨市场影响以及更少的独立随机化单位。[Wen 等出版版，§2–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wen26i/wen26i.pdf) · [Wang 等出版版，§2–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26ez/wang26ez.pdf)

## 7.9　模型推理

[正文](../chapters/ch91.html)

- 核对 Transformers 文档的因果缓存、分步输入和动态形状，以及生成配置对解码策略的影响。用 PyTorch 2.9.1 CPU、Transformers 4.57.3 实跑随机 GPT-2，三次前向的输入长度从 4、5、6 变为 4、1、1，各步 logits 在容差内相等，贪心 token 一致。末步缓存覆盖六个位置，逻辑 K/V 大小为 2,304 字节。[缓存文档源码](https://github.com/huggingface/transformers/blob/main/docs/source/en/cache_explanation.md) · [生成策略文档源码](https://github.com/huggingface/transformers/blob/main/docs/source/en/generation_strategies.md) · [示例](part_g/inference.py)
- 核对 vLLM 与 DistServe 的项目说明，区分分页管理和拆开预填充与解码的服务路径。正文用构造的时延数字解释口径，没有实测生产服务时延。测试时计算部分接回 3.23 的研究。[vLLM](https://github.com/vllm-project/vllm) · [DistServe](https://github.com/LLMServe/DistServe) · [3.23 推理时的混合](../chapters/ch22.html)
