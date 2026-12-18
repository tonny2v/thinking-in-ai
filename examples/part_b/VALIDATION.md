# 训练诊断拆为 9.2–9.5 四章并补齐工具，原 9.3–9.9 顺延为 9.6–9.12（2026-12-18）

- 起因：原 9.2 单章缺少诊断总纲，工具按训练阶段线性堆叠，调研整理的 75 个方法只写进约一半；另有 24 处 `\lambda_\max`、`s_\min` 类下标未加花括号，KaTeX 渲染为红字（本次一并改为 `_{\max}`）。
- 结构：第 9 篇新增分组「训练诊断：先测量，再归因」。9.2 训练诊断总纲（ch127）：诊断闭环、按一次训练步的数据流划分的 L0–L7 八层、四条原则、三个时间点，图 9.2-1 诊断地图，表 9.2-1 症状入口，表 9.2-2 覆盖全部 75 个方法的工具总表（每行链接到主小节），训练前检查与对照、复现。9.3 数值与信号诊断（ch128）、9.4 表示诊断（ch129）、9.5 优化动态诊断（ch130）按诊断对象展开，每个工具按“测什么→怎么算→参考值→对照与口径→常见误读”写。原 9.3–9.9（ch112、ch113、ch114、ch96、ch98、ch97、ch115）顺延为 9.6–9.12：单遍替换加哨兵，无二次顺延；ch96、ch98 中 4 处无链接的章节号人工改写；文档与 `megatron_tp.py` 文档字符串同步。导航链 ch95 → ch127 → ch128 → ch129 → ch130 → ch112；首页目录、第 9 篇导语与 `check_book.py` groups 同步。
- 程序：`signal_rank.py` 拆入新程序后删除；新增 `diag_basics.py`、`signal_numerics.py`、`representation_diag.py`、`curvature_landscape.py`，`update_curvature.py` 迁出坐标检查与非有限值定位。新增 CPU 实验：gradcheck 抓自定义反向漏项、单元测试抓漏注册/被截断/建优化器后换头、负对照、续训逐位一致与漏存一项、种子配对、平均场相关映射与 ξ_c、Pre-LN/Post-LN 逐层梯度、TwoNN、Neural Collapse、注意力熵与 Sink_ε、CKA 离群坐标翻转、Hutchinson 迹、SLQ 谱密度、Adam ε 地板、线性模式连通性壁垒。旧图 ch127-signal/rank/update-curvature 删除，数据迁入各章新图。
- 撰写与审查：4 个代理写程序并逐条对照一手来源，4 个代理写正文与图；再由 4 个独立审查者按事实、数字、推导、总纲一致性、图五个视角审查（必须改 6、应改 38、细节 31），4 个修订者处理（采纳 72、拒绝 6，均附证据）。主代理补齐跨章一致性：表 9.2-2 的 SVCCA/PWCCA 退化条件、ε 地板的坐标比例判据与 9.4、9.5 对齐。
- 运行（macOS，torch 2.9.1，numpy 2.4.0）：五个程序各跑两次，输出逐字相同；用时 diag_basics 8.2 秒、signal_numerics 11.5 秒、representation_diag 5.2 秒、update_curvature 3.6 秒、curvature_landscape 9.2 秒。正文带两位以上小数的 448 个数字中，382 个逐字出现在程序输出里，其余 66 个逐条核对为原文数字（带节/表定位）、章节号或标注的本章推导。
- 检查：`render.py` 后 `check_book.py` 通过，重复执行 render.py 无 diff，`git diff --check` 通过；全书 4866 个公式用仓库自带 KaTeX 逐个解析 0 错误；链接文字编号与目标章一致性 1405 个 0 处不一致；16 张新图 xmllint 通过并转 1400 px PNG 目检。浏览器（agent-browser，file://）：四章 `.katex-error` 为 0，无未渲染定界符，图片全部加载；1280 px 无横向溢出；390 px 下三张宽表原先撑破页面（615/512 px），加 `framework` 类并把两处不可断行的公式改写后四章均为 390 px。
- 未验证：参考文献中部分会议信息沿用知识库核验，未在 PDF 页眉上逐条确认（LiDAR、SimSiam、Zhai、Qiu、Lyle 2024、Papyan 等，各章已在笔记中列出）；标「本章推导」「本书建议」的内容只经代理与程序数值核对；续训逐位一致只在本机 CPU 与 BLAS 上验证；render.py 把一节的片段插在下一 h2 之前，节末过渡段会出现在片段之前（全书既有行为，未改）。

```text
PASS: 149 HTML pages; 7262 local links/anchors; 966 unique local resources; 333 source-derived snippets; 110 complete programs; 144 numbered chapters; 1026 linked bibliography entries in Part D–L.
```

# 新增 9.2「训练诊断」、原 9.2–9.8 顺延为 9.3–9.9（2026-12-18）

- 结构：在 9.1（ch95）与原 9.2 单机 CPU 训练（ch112）之间插入 9.2 训练诊断（ch127，锚点沿用第 9 篇 `part-training`，实验在 `examples/training/`）。导航链 ch95 → ch127 → ch112；首页目录、第 9 篇导语与 `check_book.py` groups 同步。原 9.2–9.8（ch112、ch113、ch114、ch96、ch98、ch97、ch115）顺延为 9.3–9.9：脚本按上下文改了 h1/h2、title、图表号、引用标签 S9.x、导航文字与站内链接文字，文件名与锚点 id 不变；ch25 的图号引用、ch91/ch104 的链接文字同步。脚本把 ch97 中两处链接文字二次顺延，已对照 HEAD 改回 9.9.2/9.9.3；ch96、ch98 中四处正文里的「9.x 的 ZeRO/数据并行/账本」人工改写。`megatron_tp.py` 文档字符串原写「9.3 的张量分片」（顺延前就错），改为 9.8。
- 新章内容：五节依次讲训练前核对（初始损失对 ln C、反传依赖测试、hook）、信号传播（He 递推与有限宽度涨落、tanh Jacobian 谱、残差缩放、SPP）、表示秩（erank/PR/稳定秩的 Rényi 链、matrix_rank 的阈值口径、注意力秩坍缩、dead/τ-dormant、massive activation、CKA）、更新量（逐层 ‖ΔW‖/‖W‖、Adam 稳态更新 RMS、μP 坐标检查、B_simple），以及曲率、尖峰与 NaN（HVP 幂迭代、2/η 与 EoS、Adam 38/η、logit 增长、llm.c 式 7σ 跳步、fp16 首个非有限模块、where 梯度陷阱）。3 张数据图、14 个片段、43 条文献。
- 撰写：先由 4 组调研代理整理 75 个方法并逐条对照原文核验（无被推翻项，33 项修正口径），再由子代理写两个 CPU 程序、正文与图，经事实、代码与数学、体例三路审查后修订。修订要点：μP 与 SP 在宽度 64 不重合（两者初始化分布不同），改为只比较斜率；无归一化 α=1 残差的「坍缩」是尺度与 logit 爆炸（中心化 erank 仍为 34.0），补 Pre-LN 对照（57.5）；He 理论值是对数正态带的均值，补 100 种子复核；matrix_rank=152 来自第 49 层 103 个死单元造成的结构秩，不是阈值偶然。新推导（逐层方差 5/n、BF16 半间距、PR 有限样本偏差、Kosson 时间常数）标为「本章推导」。
- 运行（macOS，torch 2.9.1，numpy 2.4.0）：`signal_rank.py` 约 7.4 秒，`update_curvature.py` 约 3.7 秒，均退出 0、两次输出逐字相同。关键输出：初始损失 4.1813（ln 64=4.1589），N(0,1) 读出层 16.12；He 网络第 50 层 RMS 0.968（理论 1.41），中心化 erank 191.1→34.8，matrix_rank 152/256；100 种子 RMS/理论中位数 0.83；临界 tanh Jacobian 高斯 64% 方向 s<1e-3，正交 s∈[0.46,0.86]；纯注意力第 2 层 erank 1.3；AdamW 稳态更新 RMS/lr 0.230（理论 0.229）；SP 坐标斜率 +0.94/+1.50，μP −0.02/−0.02；B_simple 闭式 33.0、逐样本 32.8、两档 33.7；HVP 幂迭代 λ_max 2.286904 与完整 Hessian 一致；η=0.4 时 λ_max 停在 2/η=5.0；7σ 跳步命中 1200/1400/1401；where 陷阱梯度 [nan, nan, 0.25]，双重 where 后 [0, 0, 0.25]。
- 检查：`render.py` 后 `check_book.py` 通过，重复执行 render.py 无 diff，`git diff --check` 通过；「链接文字编号 = 目标章实际编号」校验 1262 个链接 0 处不一致（顺手修正一处预存错误：ch125 → ch27#section-5-4-5 的链接文字由 5.4.5 改为实际编号 5.4.7）；3 张新图 xmllint 通过，rsvg-convert 转 1400 px 目检无溢出或重叠，图上数字与程序输出一致；新章 51 个外链全部返回 200。
- 未验证：页面未在浏览器中目检（KaTeX 渲染、手机宽度）；新章正文约 2.6 万字符（不含代码与文献），是全书最长的一章（次长 ch27 约 2.1 万）；标「本章推导」的几处推导只经子代理与程序数值核对，未经独立人工审阅；Andreyev & Beneventano 的 NeurIPS 2026 版本只核对到会议页面。
- 顺手修正预存问题：ch87-token-loop、ch91-generation-loop、ch92-decode-layer、ch94-budget-ledger 四张图中 6 处「见 9.x」是第 6 篇插入前的推理篇编号，改为 10.5、10.6、10.6.2、10.2、10.2.3、10.5.3、10.3（逐条对照目标节内容），xmllint 通过并转 PNG 目检无溢出。

```text
PASS: 146 HTML pages; 6834 local links/anchors; 947 unique local resources; 305 source-derived snippets; 107 complete programs; 141 numbered chapters; 904 linked bibliography entries in Part D–L.
```

# 补验第 6 篇：锁定环境复跑、浏览器目检与文献正式版（2026-12-03）

- 锁定环境复跑：新建 Python 3.12.11 + PyPI torch 2.9.1 CPU（BLAS=Accelerate）+ numpy 2.3.5/2.4.0 + scikit-learn 1.7.2 的临时环境，`examples/data/` 10 个脚本全部退出 0（`-W error::FutureWarning` 无告警），9 个脚本末行输出与 sklearn 1.8 环境逐字相同。
- 发现并修正：`feature_crosses.py` 的交叉层与 MLP 误差随 torch 构建而变（同为 torch 2.9.1、同 numpy：conda-forge OpenBLAS 构建得交叉层 8.5e-7、MLP-16/128 区间内 0.070/0.062；PyPI Accelerate 构建得 1.7e-7、0.063/0.052；区间外两者均 0.30/0.31）。6.8.4 原文引用的是 OpenBLAS 构建的数字，已改为锁定环境数字，并注明换构建后的取值，量级结论不变。
- 浏览器（agent-browser，本地 http.server，1280×900 与 390×844）：10 个新章与 ch27 无 `.katex-error`、无未渲染的 `\(`/`\[`、无横向溢出；强制取消懒加载后所有图片 naturalWidth>0；目检 5.4.8 表 5.4-1、6.6 手机宽度首屏与首页第 6 篇目录。
- 文献正式版：9 条原只引 arXiv 的条目补上正式出处并保留 arXiv 链接（正文节号仍按 arXiv 版本）：DCLM（NeurIPS 2024 D&B）、Zhao 等（ACL 2024）、Ding 等（ICML 2024）、Park 等（Findings of ACL 2024）、Xu 等（ICML 2024）、DeepSeek-R1（Nature 645:633–638）、DAPO（NeurIPS 2025）、Josse 等（Statistical Papers 65(9)，2024）、rStar-Math（ICML 2025）。新链接均返回 200，会议页标题与论文题名一致。
- 未验证：Tülu 3 是否有会议版没能查到，Step-DPO、VC-PPO、VAPO、Qwen3、DeepSeekMath、Pile、Gopher、FIM、GPT-4、Llama 3、Cutout、PPO 仍按 arXiv 引用（据检索没有正式版或无法确认）；R1 的 Nature 版正文未与 arXiv 版逐数核对。

```text
PASS: 144 HTML pages; 6675 local links/anchors; 936 unique local resources; 289 source-derived snippets; 104 complete programs; 139 numbered chapters; 853 linked bibliography entries in Part D–L.
```

# 新增第 6 篇「数据：样本与特征」、原第 6–12 篇顺延，并扩写 5.4 强化学习（2026-12-03）

- 结构：在第 5 篇与原第 6 篇之间插入第 6 篇（锚点 `part-data`，实验在 `examples/data/`），10 章分两组。样本组：6.1 来源、抽样与分布偏移（ch116），6.2 标签（ch117），6.3 权重、配比与负采样（ch118），6.4 增强与合成（ch119），6.5 大模型预训练数据（ch120），6.6 大模型后训练样本（ch125）。特征组：6.7 编码（ch121），6.8 交叉（ch122），6.9 泄露与训练–服务一致性（ch123），6.10 选择与归因（ch124）。导航链 learning-validation → ch116 → … → ch120 → ch125 → ch121 → … → ch124 → ch64；`check_book.py` 的 groups 与 part_ids 同步。
- 顺延：原第 6–12 篇改为第 7–13 篇，文件名与锚点 id 不变。脚本按上下文改了 h1/h2、title、目录、图号、引用标签 S6.x→S7.x 等、导航文字、站内链接文字与「第 N 篇」。歧义编号逐条人工判定：100 处待判中 12 处二级编号判为章节引用；61 处数值（如「7.7 个百分点」「7.5B」）、论文节号「§6.2」保持不变。文档与脚本注释同步顺延，intro.html 的全书地图与 index 的研究笔记链接手工改写。
- 过程事故：文档重编脚本导入了顶层直接执行的 `renumber.py`，导致全书被二次顺延。已从 HEAD 恢复全部被跟踪文件，重跑一次重编；不受 git 跟踪的 CLAUDE.md 与 `examples/data/README.md` 手工改回。复核：全书「链接文字编号 = 目标章实际编号」校验 0 处不一致（6,675 个本地链接与锚点）。
- 5.4（ch27）：新增 5.4.3 三条主线（价值与信用分配、策略优化、探索与算力分配，配图 5.4-2）、5.4.4 两次耦合（AlphaZero；推理模型）、5.4.8 语言模型后训练的三要素（表 5.4-1）。原节显示号顺延，id 不变；参考文献由 12 条增至 32 条。用户材料中三处按原文修正：R1 补充材料 G.2 报告 PRM 与 MCTS 未奏效，MCTS+PRM 写为研究路线（rStar-Math、AlphaProof、Lightman PRM、Math-Shepherd）；DPO 写为由 KL 约束目标推出的离线偏好损失，是策略线的旁支；RND 与伪计数分写。
- 撰写：7 个子代理分写 10 章与 5.4，主代理负责全部共享文件。新增论文数字均对照原文 PDF 的节、表、图。用户提供的订票 Agent 样本用作 6.6 的贯穿例子（教学设定）；查不到出处的做法写成本书的设计建议（配套变体、label_reason、保存行为 logprob 与策略版本、跨 tokenizer 按字符边界对齐）。
- 运行（macOS，Python 3.11，torch 2.9.1，numpy 2.4.0，scikit-learn 1.8.0）：`python examples/data/run_all.py` 中 10 个脚本全部退出 0，关键输出：MAR 下 IPW 0.601（真值 0.600），μ=1 时 ESS/n 0.370；偏斜表 κ 0.444，前向校正 0.826（噪声标签直接训练 0.717），置信学习精确率 0.929；欠采样先验校正后平均概率 0.0101（基率 0.0100），logQ 校正后 RMSE 1.16→0.36；平移增强 0.56→0.79，SMOTE k=40 越界 15%；LSH 召回 0.932，13-gram 原文污染召回 1.00、改写后 0.00；SFT 监督 16/41 个 token，GRPO 优势 ±0.866，反向 KL 枚举 0.6624、采样估计 0.6639；目标编码样本内测试 AUC 0.730、K 折 0.749，哈希碰撞率 0.2636（理论 0.2630）；未见组合 AUC：显式交叉 0.587、FM 0.815；窗口泄露离线/线上 AUC 0.866/0.688，先选特征后 CV 0.967、折内选择 0.600；x2 边际/条件置换 0.215/−0.002。
- 检查：`render.py` 后 `check_book.py` 通过，重复执行 render.py 无 diff，`git diff --check` 通过；9 张新图 xmllint 通过，rsvg-convert 转 1400 px 目检无溢出或重叠；正文「片段 N」引用与生成编号一致；新章与 5.4 的 169 个外链中，普通链接全部返回 200、DOI 全部已注册。
- 未验证：页面未在浏览器中目检；脚本只在 scikit-learn 1.8 上运行过（书中锁定 1.7.2，所用 API 两版都有）；部分文献只引 arXiv 版本，未核对正式发表信息（DCLM、rStar-Math、Tülu 3、VC-PPO、VAPO 等）；R1 只对照了 arXiv 当前版本；feature_attribution.py 在高负载机器上用时超过 30 秒的目标。

```text
PASS: 144 HTML pages; 6675 local links/anchors; 936 unique local resources; 289 source-derived snippets; 104 complete programs; 139 numbered chapters; 853 linked bibliography entries in Part D–L.
```

# 第 1 篇拆为 8 章并逐章扩写（2026-12-02）

- 结构：原 1.1 单章 9 节拆为 8 章：1.1 从可计算的问题开始（`a-history.html`，兼全篇入口）、1.2 符号主义（新 `a-symbolic.html`）、1.3 统计学习（新 `a-statistical.html`）、1.4 深度学习（新 `a-deep-learning.html`）、1.5 强化学习（新 `a-reinforcement.html`）、1.6 序列与 Transformer（新 `a-transformer.html`）、1.7 规模与基础模型（新 `a-scale.html`）、1.8 生成、推理与工具（新 `a-generative.html`）。每章 4 节，正文合计约 3.07 万汉字（各章 2.9k–4.8k）。原 h2 id 随节迁入新章；`a-history.html` 的“1.1.4 本篇路线”以同名 `li id`（history-2…6、statistical-learning、reinforcement-learning、scale-and-compute）保留旧锚点并链到新章。导航链 a-history→a-symbolic→…→a-generative→b-intro；首页目录与 `check_book.py` groups 同步。图号随章重编（原图 1.1-2/3/4/5 → 1.4-1、1.6-1、1.7-1、1.7-2），新增图 1.2-1、1.3-1、1.5-1、1.7-3（教学设定，按 Schaeffer 等 2023 §2 公式计算）、1.8-1。含公式的 1.2、1.7、1.8 在 head 中加载本地 KaTeX 与 `math.js`（原 1.1 页面未加载，公式显示为原文）。
- 撰写：四个子代理各写两章，只改本章文件与新图；新增数字逐条对照一手原文（页码、节、表、图写在正文）。主代理抽查 AlphaGo/AlphaGo Zero/AlphaZero 对局数字、XCON 772 条规则、LeNet-5 0.95%、Seq2seq 34.8/36.5、Bahdanau 表 1、Kojima、自洽性解码、DDPM、Schapire 等 letter 数据，与原文一致。未核实而未写：Logic Theorist“38/52”、MYCIN 临床使用、FGCS 预算（来源 404）、GAN 模式崩塌、Jelinek“fire a linguist”引语、DQN 扩展数据表 3 分数、VGG 数字、AlphaZero 预印本受到的批评。转引说明：FGCS 与 DENDRAL 经 Nilsson 2010 转引；Samuel 1959 的“38 个参数”原扫描件 OCR 不清，按上下文推定（16 项有原文直接佐证）；Hochreiter 1991 经 LSTM 1997 摘要转引；Williams 1992、Bengio 等 1994、Gers 等 2000、Elman 1990、VC 1971、Cooper 1990 只用于无数字概括。
- 检查：`render_toc.py`、`render.py` 后 `check_book.py` 通过，`render.py` 重复执行无 diff；5 张新图 `xmllint` 通过并用 rsvg-convert 转 1400 px PNG 目检，无溢出或重叠；每章图注均在正文被引用（补了图 1.5-1 的引用句），继续阅读按年份升序。第 1 篇 133 个外链中 96 个返回 200，其余 37 个全是 doi.org 链接（出版商拦截脚本请求，返回 202/302/403），59 个 DOI 经 doi.org handle API 查询全部已注册。
- 未验证：页面未在浏览器中目检（KaTeX 渲染只由子代理在 1.7/1.8 页面上确认）；部分会议名称（Kingma ICLR 2014、Goodfellow NIPS 2014、Gao ICML 2023、Garg NeurIPS 2022、Lipman ICLR 2023）未逐条打开会议论文集核对；Hinton–Salakhutdinov 2006 页码按 PDF 页脚推断；Schapire 等数字取自 ICML 1997 版。

```text
PASS: 134 HTML pages; 6135 local links/anchors; 896 unique local resources; 247 source-derived snippets; 94 complete programs; 129 numbered chapters; 703 linked bibliography entries in Part D–L.
```

# 第 1 篇历史页扩写（2026-12-02）

- 范围：`chapters/a-history.html` 由 6 节扩为 9 节，原有 h2 id（history-1…6）全部保留。新增 1.1.2 符号主义（Logic Theorist/GPS、《Perceptrons》及其争议、Lighthill 报告、MYCIN 与 R1/XCON、第二次寒冬）、1.1.3 统计学习（贝叶斯网络、HMM、SVM、AdaBoost、Viola–Jones、随机森林）、1.1.5 强化学习（Samuel、TD、Q-learning、TD-Gammon、DQN，AlphaGo 回指 1.1.4）、1.1.7 规模与算力（AI and Compute、TPU、Kaplan、Chinchilla、Common Crawl、Bitter Lesson 标为观点）；1.1.9 改写为生成、后训练、推理时计算（CoT、o1 标为厂商博客、DeepSeek-R1）与工具（Toolformer、ReAct）。新增图 1.1-4 `figures/a-history-chinchilla.svg`（数据取自 Hoffmann 等 2022 表 1、表 3），原图 1.1-4 顺延为 1.1-5。“继续阅读”由 25 条增至 55 条，按年份排序。正文约由 3.2k 增至 10.2k 字（不计图注）。
- 检查：`render_toc.py` 后 `check_book.py` 通过；`git diff --check` 通过；新图用 rsvg-convert 渲染目检。58 个外链中 13 个 doi.org 链接因出版商拦截脚本请求返回 403/202/302/502，经 doi.org handle API 确认均已注册可解析；其余返回 200。
- 撰写由子代理完成，每个数字核对原文（含章节/表/图位置）；主代理复核了图与 DQN、Chinchilla、TPU、Kaplan、CoT 等关键数字。未核实而删去：Logic Theorist“52 个定理证出 38 个”、《R1 Revisited》规则数、MYCIN 未进入临床常规使用、《Perceptrons》奇偶性与连通性定理的原文表述。Lighthill 报告只写“署期 1972 年 7 月”（出版年各处记作 1972 或 1973）。DeepSeek-R1 的 77.9% 取自 Nature 版本 / arXiv v2。
- 未验证：页面未在浏览器中目检。

```text
PASS: 127 HTML pages; 6002 local links/anchors; 884 unique local resources; 247 source-derived snippets; 94 complete programs; 122 numbered chapters; 703 linked bibliography entries in Part D–L.
```

# 第 8 篇按硬件重排并新增 4 章（2026-12-02）

- 结构：第 8 篇改为四组。共同基础 8.1（ch95）；CPU：8.2 单机 CPU 训练（新 ch112）、8.3 参数服务器（新 ch113）；GPU 单卡：8.4 显存账本与吞吐（新 ch114）；GPU 多卡：8.5 DDP 与 Accelerate（ch96，原 8.2）、8.6 FSDP2 与 DeepSpeed ZeRO（ch98，原 8.4）、8.7 Megatron（ch97，原 8.3）、8.8 序列/上下文/专家并行（新 ch115）。文件名不变；首页用 `toc-group` 分组；导航链 ch84→ch95→ch112→ch113→ch114→ch96→ch98→ch97→ch115→ch91；`check_book.py` 的 groups 同步。
- 搬移：原 8.2.3 FSDP2 移入 ch98 成为 8.6.2；原 ch96 的 ZeRO 账本段与 `figures/ch96-memory-comm-ledger.svg` 与 ch98 的表和图重复，删除；ch98 的通用每参数账本、激活与碎片例子、ZeRO-Offload 单卡推导改为指向 8.4.1/8.4.4；第 8 篇收尾段从 ch98 移到 ch115 并改写。ch96/97/98 的节号、图号、引用标签（S8.5/S8.6/S8.7）按新编号重编，参考文献按年份重排；ch25 的“图 8.3-2”、ch104 的“8.3 并行训练”同步改为 8.7。
- 新章由四个子代理分别撰写（各自只写本章 HTML、实验脚本与 SVG），主代理负责全部共享文件。独立审查代理对照固定版本源码与论文核对约 100 项具体论断，未发现数值或定理错误；采纳的修正 9 项：checkpoint 的设备 RNG 取自输入张量设备、删除 ch98 一处来源不支持的引用、SSP 引理 1 的排序表述与 s≥1 假设、8.8.4 的 AG/RS 次数补注反向额外 all-gather、Switch“丢弃少于 1%”与辅助损失拆成两句、8.2 计时改写为“各轮波动”、intra-op 线程数在首次使用时确定、OpenBLAS 逐位一致的原因改为未核实推测、去掉 8.8.4 重复的 Megatron 建议并改写收尾段。
- 运行（macOS M1 Pro CPU，Python 3.11，torch 2.9.1 conda-forge 构建；Accelerate 1.16.0 在隔离 venv）：第 8 篇 9 个脚本全部退出 0。新增脚本输出：
  - `cpu_threads.py`：OMP_NUM_THREADS=3 给出 3 个 intra-op 线程；1/2/4 线程更新最大差 0；worker [0,1,0,1,0,1]、种子 base_seed+id；流式数据 12→6 条；BF16 autocast 梯度相对误差 0.38%。
  - `parameter_server.py`：RPC 2 分片 2 worker 4 步 BSP 等于同步 SGD；事件模拟（教学设定）s=0/1/3/ASP 用时 144/139/127/31、超额损失 0/0.0078/0.0528/0.1909。子代理做了 5 种变异，均按预期失败。
  - `activation_memory.py`：FP32 Adam 实测 16 B/参数；保存激活 163840→16384 B，前向 16→32 次，梯度逐位相同；torch.compile 断图 1 处、重编译 1 次。
  - `context_expert_parallel.py`：序列并行、Ring Attention、Ulysses 与整段注意力一致；之字形负载 [34]×4；容量因子 1.0/1.25/2.0 丢弃 [2,1,0]。子代理做了 10 种变异，均被断言捕获。
- `render.py` 重复执行后 diff 不变；`git diff --check` 通过；新 lesson 图 lesson-ch112–115 用 rsvg-convert 目检（ch115 第一框溢出，已缩短 flow 文案）；新章外链由各子代理逐个检查返回 200。
- 未验证：所有多 GPU 路径（FSDP2、ZeRO、Megatron CP/EP、Ulysses、TE p2p）与 GPU 显存峰值、加速比，正文均标为依据源码/论文、未实跑；参数服务器真实多进程只跑了 s=0；oneDNN/channels_last/CPU BF16 的速度未测（本机构建 USE_MKLDNN=0）；NUMA 未测；页面未在浏览器中目检（本地服务器与浏览器截图被权限拦截），只核对了首页目录 HTML 结构。

```text
PASS: 127 HTML pages; 5987 local links/anchors; 883 unique local resources; 247 source-derived snippets; 94 complete programs; 122 numbered chapters; 703 linked bibliography entries in Part D–L.
```

# 8.2.4 Accelerate 补节（2026-12-02）

- 范围：`ch96.html` 新增 8.2.4“Accelerate：同一个训练循环怎样换后端”及参考文献 S8.2-8、S8.2-9（Accelerate v1.16.0 源码与文档，固定到提交 f938aab，6 个链接均返回 200）；新增 `examples/training/accelerate_step.py`，`snippets.json` 第 96 章加入该程序与 1 个片段；`requirements.txt` 增加 `accelerate==1.16.0`（2026-11-16 发布）；同步更新 `examples/training/README.md`、`examples/part_b/README.md`、`BOOK_STRUCTURE.md`、`RESEARCH_H_I.md`。
- 依据：逐行读取已安装的 Accelerate 1.16.0 源码（`accelerator.py` 的 prepare/accumulate/no_sync/backward/save_state，`optimizer.py`，`scheduler.py`，`checkpointing.py`，`utils/megatron_lm.py`），并确认 GitHub 上该提交的 `scheduler.py` 与安装版本逐字节一致。
- 环境：macOS CPU，Python 3.11，Torch 2.9.1，Accelerate 1.16.0（隔离 venv 安装）。
- `accelerate_step.py`：两个 Gloo rank、各累积 2 个 microbatch（条数 1、2 与 1、1）。断言第 1 个 microbatch 处于 no_sync（本地梯度 −1、−4），均值损失经 `backward` 后的梯度为 −6.25，按全局条数加权（×K×N_DP/N_valid）后为全批均值 −7.6，一次更新后 LambdaLR 前进 2 步。变异检查：去掉 ×K 补偿后断言失败。
- `render.py` 重复执行后 diff 不变；`git diff --check` 通过。
- 未验证：FSDP2、DeepSpeed、Megatron-LM 后端经 Accelerate 的实际运行；`save_state`/`skip_first_batches` 的断点续训只依据源码，未实跑；页面未在浏览器中目检（只新增文字段落与代码片段，未改样式）。

```text
PASS: 123 HTML pages; 5753 local links/anchors; 865 unique local resources; 228 source-derived snippets; 90 complete programs; 118 numbered chapters; 672 linked bibliography entries in Part D–L.
默认均值损失 -6.25；按全局条数加权 -7.6；学习率计划一次更新前进 2 步
```

# 第 1–4 篇事实审阅与代码修订（2026-12-02）

- 范围：逐章复核第 2 篇 2.1–2.24 和第 4 篇 4.3–4.16 的实验脚本，以及 3.4 的分词实测。章节代理只改各自的脚本，`snippets.json`、`render.py`、运行器和本记录统一由集成步骤修改。环境：macOS CPU，Python 3.11，Torch 2.9.1，Transformers 4.57.6，tokenizers 0.22.2。
- 基础课程（foundations/）：
  - 2.1 `tensors.py`：片段 2 新增断言，改视图写回原表（`view.add_(100)` 后 `x[0,0]==100`，随后复原）；片段 5 新增重复下标对照（`c[idx]+=1` 得 [0,1,0]，`index_add_` 得 [0,2,0]）。描述 x 的注释移到 docstring 之后，并删除重复注释。
  - 2.2 `layout.py`：片段 3 改为 H=2、Lq=3、Lk=5、d=4，并断言形状 (1,2,3,5)，各轴长度不同，轴错位会直接暴露。lesson-ch29 改为“一份存储、三个视图”的 stride/offset 图。
  - 2.3 `autograd.py`：拆出 VJP 片段和梯度累积片段，共 5 段。说明中注明代码里的 `scalar` 就是正文的 z=2，沿 [3,4] 反传得到 19。
  - 2.4 `mlp.py`：删除重复注释；`XORModel` 增加 `width` 参数（默认 8，种子 7 输出不变）。新增 `mlp_seeds.py`，复现 2.4.4 的宽度与种子扫描，已加入运行器并列入章末完整代码。扫描在教学设定下进行，不代表 MLP 一般的可训练性。
  - 2.5 `training.py`：裁剪部分改为检查 `previous_norm > 0.1` 且方向不变；累积部分同时比较 weight 和 bias；dropout 加入 {0,2} 重缩放断言和 eval 下的 `requires_grad` 断言。随机数消耗不变。片段 1/3 的分界前缀改为 `before =`。
  - 2.6 `convolution.py`：新增断言：翻转核得到 −3；padding=1 时输出整张 4×4，末行为 [−2,−3,−3,−2]；unfold 形状为 2×18×16；权重数为 54/864/4704（不计偏置）。lesson-ch33 的说明随 flow 更正。
  - 2.7 `cnn_resnet.py`：新增三组断言。BN 缓冲区：`requires_grad=False`，train 模式下 running_mean 更新，eval 模式下不更新。stride=2 采样相位：[0,1,0,0]→[0,1,1,0]→[0,0,1,0]。零填充依赖位置：中心总和 36，角落 25。lesson-ch34 改为专门的并行残差块图。
  - 2.8 `recurrent.py`：更正 MemoryGRU 的注释。新增 `recurrent_jacobian.py`，即图 2.8-2 的数据来源（k=5 时手工雅可比连乘与 autograd 一致）；新增 `recurrent_length_sweep.py`，复现 2.8.3 的长度扫描。两者均已加入运行器。lesson-ch35 中 h0 的标注改为“初始状态”。
  - 2.9 `sequences.py`：补齐位置置零；新增断言：按末位置 gather 的结果等于 h_n；不 pack 时有效前缀输出不变，但短序列末状态偏离超过 1e-2。损失值不变（0.8154 / 0.8031 / 0.7755 / 0.7156）。新增片段“按末位置取状态，并与不 pack 对照”；lesson-ch36 改为本章专用的四栏图。
  - 2.10 `autoencoder.py`：只用重建项检查 VAE 的 mu/logvar 梯度，用 detach 切断采样路径的变异体现在会失败；瓶颈重建与秩 1 PCA 保留集参照对比（0.00059 vs 0.00033，断言小于 3 倍）。
  - 2.11 `vae.py`：单独检查采样项梯度，并与链式法则手算结果对照；总梯度拆成采样项和 KL 解析梯度两路核对。z.detach、σ.detach 变异体都会报错。新增片段“只对采样项求导”；lesson-ch38 改为带前向/梯度双线的计算图（`arrow()` 新增可选 `dash`/`marker` 参数，默认输出不变，lesson-ch39 字节不变）。
  - 2.12 新增 `gan_counterfactuals.py`，已加入运行器：去掉 detach、去掉冻结、对 D 前向套 no_grad 三个反事实。新增 `gan_trajectory.py`，约 20 秒，不加入运行器，单独运行通过。片段说明改为“冻结 D 只省去 D 参数的梯度，no_grad 会切断 G 的梯度”。
  - 2.13 `gan_diagnostics.py`：加入“挤在两峰之间”的反例、3σ 覆盖统计，以及只对惩罚项求参数梯度的二阶路径断言。create_graph=False 的变异体会失败。
  - 2.14 `attention.py`：扰动未来位置时 Q/K/V 一起改；新增 MHA 掩码取反断言。变异检查：沿查询轴做 softmax 时，只扰动 V 的最大变化为 0，Q/K/V 一起扰动为 1.87；把 `allowed` 直接传给 MHA，断言失败。
  - 2.15 `multihead.py`：新增两项断言：直接 reshape 形状合法但数值不同；逐头乘对应 4 列后相加，结果等于 out_proj。
  - 2.16 `transformer.py`：测试 NLL 下限断言，floor=4·ln2/72≈0.0385，允许区间 [0.9·floor, floor+0.01]。新增 `transformer_shift_probe.py`，即图 2.16-2 的复算脚本，已加入运行器并列入章末完整代码。
  - 2.17 `transformer_tasks.py`：新增三项断言：未选位置的 logits 梯度为 0；右侧 token 影响遮挡位置；去掉 tgt_mask 后早期输出改变（反例）。运行时仍有原本就存在的 `enable_nested_tensor` UserWarning，来自 nn.Transformer 内部编码器（nhead=3），不影响断言。
- 生成与架构（architectures/）：
  - 2.18 `unet.py`：在融合层分别检查 skip 通道（0–3）和上采样通道（4–11）的梯度。原因：浅层 `local` 是两条支路的共同上游，它有梯度不能证明 skip 被用到。新增 `unet_ablation.py`（约 45 秒），已加入运行器，列入章末代码，并新增片段“移去一条通路的干预”。
  - 2.19 `diffusion.py`：只改注释，PASS 行不变。lesson-ch46 改为 Algorithm 1/2 并列的训练与采样图。
  - 2.20 `flow_matching.py`：新增闭式边缘速度场断言：MSE 下界约为 π/2；Euler 积分 1/4/16/64 步的尺度为 0/0.72/0.9227/0.9801。新增片段 4。
  - 2.21 `dit.py`：零门控首次反向时，调制头只有两个写入门行获得梯度（块范数 [0,0,0.2237,0,0,0.2050]）；shift/scale、注意力、FFN 和时间编码的梯度均为 0。
  - 2.22 `loop_transformer.py`：逐个核对全部共享参数的梯度，并补上 norm1/norm2。
  - 2.24 `linear_attention.py`：新增分块形式（C=3、L=8，按 3/3/2 分块），chunk=1/2/3/8/16 时都与递推等价；把块内掩码改成 `tril(-1)` 的变异会被检出。PASS 文案由“chunk state”改为“state carry; chunkwise form”。
  - 4.10 `llama.py`：先扰动 RMSNorm 权重再重算；手工错位交叉熵；GQA 缓存形状与字节数 8192 B。新增片段“缓存形状与字节数”。
  - 4.11 `qwen.py`：Q/K norm 权重改为非平凡值；删除 MoE 中未使用的 intermediate_size；设置 norm_topk_prob=True；断言 loss = CE + coef·aux。片段 3 拆出新片段“返回损失 = 交叉熵 + 辅助项”。
  - 4.12 `rankmixer.py`：新增断言：交换 x_0^(1) 与 x_1^(0) 后输出逐位相等。把残差改为 2x+P(x) 的变异会失败。lesson-ch58 的两行说明下移，避免贴住网格。
  - 4.13 `gpt2.py`：缓存位置反例：新 ID 错标为位置 0、1 时，logits 最大差 0.2196；正确续算差为 0。
  - 4.16 `sasrec.py`：无标签格即使误填负例也拿不到梯度。
- 领域（part_b/ 与 domains/）：4.3 `vision.py` 去掉冻结断言外层的 `no_grad`（原断言为空检查）；4.4 `classic_language.py` 改用词频与末字相同、只有前文顺序不同的对照，lesson-ch53 随之改为三栏图；4.5 `recommendation.py` 加入 RQ 误差、码字数、非法码、前缀约束和碰撞候选；4.6 `multimodal.py` 设置 eos_token_id=3，断言 EOS 位置池化，以及文本批次翻转时 logits_per_image 列交换；4.7 `ai4s_molecules.py` 补键角几何断言；4.8 lesson-ch62 横轴移到曲线中线 y=195。
- 共享文件：`snippets.json` 更新 29 章的片段说明、分界前缀、flow 或章末程序列表；片段由 219 段增至 227 段，完整程序由 86 份增至 89 份（新增 `mlp_seeds.py`、`transformer_shift_probe.py`、`unet_ablation.py`）。`render.py` 新增或重写第 29、34、36、38、46、53 章的示意图分支，修改第 28、35、58、62 章的分支。第 33、49、77 章只有 SVG 的 `<desc>` 随 flow 变化，第 44、56 章的通用流程框随 flow 改写，其余 lesson 图字节不变。`foundations/run_all.py` 增至 22 个脚本（17 课 + 5 个复现检查）；`architectures/run_all.py` 增至 16 项。README 的 2.4–2.5 行补入 `mlp_seeds.py`。`RESEARCH_D_F.md` 中的 DLRMv3 链接固定到提交 3fbc329（旧链接 404，新链接 200）。
- 保守处理：下文历史记录里的旧 PASS 行保持原样，不改写（2.10、2.11、2.13、2.20、4.5、4.10 曾请求改写，2.15、2.16、2.24 要求保留）；新 PASS 行一律记在本条。以下可选项未采纳：4.12 的对称性片段、4.4 的全书节点标签改名、2.9 图中的偏差数值行。2.8、2.12 的新脚本未列入章末代码（两位代理均不建议）。
- lesson-ch28/29/34/35/36/38/44/46/53/56/58/62 已用 `rsvg-convert -w 1600` 转成 PNG 目检：白底、Okabe-Ito 色系，文字无重叠或截断。lesson-ch29 的 stride 算式原本被箭头穿过，已移到各视图下方；下标改写为 `stride[0]`，因为 `₀` 在 rsvg 字体下显示异常。
- `render.py` 重复执行后，HTML、SVG 与目录哈希不变；`git diff --check` 通过。

```text
mlp_seeds PASS: solved/100 by width {1: 0, 2: 21, 3: 51, 4: 65, 8: 94} ; width 8 no ReLU 0 ; width-8 failures {5: 'all-0.5', 17: 'two-stuck', 19: 'two-stuck', 36: 'two-stuck', 56: 'all-0.5', 81: 'all-0.5'} ; rescued at 3000 steps [56]
convolution PASS: local edge; flip and padding; unfold equivalence; output size; weight count; depthwise isolation; gradients
cnn_resnet PASS: projected shortcut, freezing, BN buffers, interior equivariance, stride phase, padding
recurrent_jacobian PASS: manual chain = autograd; rho=0.5 vanishes, rho=3.0 explodes; GRU update-gate bias +3 keeps k=20 gradient
50 GRU 1.000 1.000 1.000 0.500 1.000 mean=0.900
recurrent_length_sweep PASS: RNN 15/15 runs at 1.000; GRU length-50 mean=0.900
sequences PASS: packed/individual agreement, last-position state, unpacked contrast, valid-token loss, gradients
autoencoder PASS: 3->1->3 reconstruction MSE=0.00059 (rank-1 PCA 0.00033); VAE reparameterization/KL gradients (untrained)
vae PASS: stochastic samples, sample-path gradients dmu=[0.917, -1.078] dlogvar=[0.430, 0.430], analytic KL, deterministic decoding
gan_diagnostics PASS: mode collapse and off-mode counterexamples; penalty-only second-order path
no-detach first step: |leak|=0.0526, |g|=0.0570, cos=-0.9945, |leak+g|/|g|=0.127
no-detach Adam first update: |dG|=0.0242 (correct 0.0242), cos=0.29, sign flips=35%; after 120 steps mean=1.73, std=0.13
gan_counterfactuals PASS (teaching setup: seed 7, CPU)
multihead PASS: split/merge equivalence; wrong reshape differs; heads add; cross-attention axes; query gradients
transformer PASS: pre-norm causal decoder; shifted loss at floor 0.0385; future isolation; synthetic NLL 1.8305->0.0390
shift0 1.9747->0.0008 / shift1 1.8305->0.0390 / shift2 1.4967->0.0215
transformer_shift_probe PASS: shift-1 floor 0.0385; shift-2 floor 0.0210; only shift-1 lands in its band
All seventeen foundation lessons and five reproducibility checks passed; no external data or checkpoints.

step 2500: D(real)=0.497, D(fake)=0.498, q05=1.847, q95=2.183; 2ln2=1.386, ln2=0.693
seeds 0-9 std at 3000: 0.47,0.12,0.10,0.28,0.32,0.07,0.12,0.09,0.16,0.09
gan_trajectory PASS (teaching setup; not a convergence claim)

full     boundary_err=0.1819 interior_err=0.0113
no_skip  boundary_err=0.2108 interior_err=0.0079
no_deep  boundary_err=0.1882 interior_err=0.0156
unet ablation PASS: skip helps boundaries, deep path helps interiors
flow_matching PASS: path endpoints, conditional velocity gradient, reverse-time oracle integration, marginal-field Euler error
linear_attention PASS: matrix=recurrent; Q/K/V gradients; state carry; chunkwise form; delta correction
llama PASS: real tiny Llama, RMSNorm, SwiGLU, shifted causal loss, GQA cache 8192 B
qwen PASS: real dense/MoE configs, per-head weighted Q/K RMSNorm, router axes/top-k, loss = CE + aux
All sixteen architecture experiments passed; no pretrained checkpoints.

recommendation PASS: causality; next-item gradient; RQ error [7.62, 5.08, 3.14]; 14 codes for 24 items; 2 invalid codes; prefix 2 allows [1, 3]; collision (0, 0) -> [1, 15, 17]
All twelve offline experiments passed. No pretrained checkpoints were evaluated.
All three AI4S/embodied mechanism experiments passed; no pretrained models or hardware actions.

PASS: 123 HTML pages; 5750 local links/anchors; 864 unique local resources; 227 source-derived snippets; 89 complete programs; 118 numbered chapters; 670 linked bibliography entries in Part D–L.
```

## 3.4 字节级 BPE 实测（第 3.4.3 节、图 3.4-4）

- 分词器：Qwen/Qwen2.5-1.5B 的 tokenizer.json，快照 8faed761d45a263340a0528343f099c05c9a4323，tokenizers 0.22.2。文件取自本地 HF 缓存，不属于离线运行器。
- 命令：`python3 -I -c "import sys; from tokenizers import Tokenizer; t=Tokenizer.from_file(sys.argv[1]); print(t.get_vocab_size()); e=t.encode('我不喜欢免费试用'); print([t.decode([i]) for i in e.ids]); print(t.encode('龘').tokens)" <snapshot>/tokenizer.json`
- 输出：词表大小 151665（含特殊符号）；切分为 ['我不', '喜欢', '免费', '试', '用']。'龘'（UTF-8 为 e9 be 98）切成 2 个单元，tokens ['é¾', 'ĺ']（ids 82912、246），按字节级映射分别对应 [e9 be] 和 [98]。“我不喜欢免费试用”共 24 字节：e6 88 91 e4 b8 8d e5 96 9c e6 ac a2 e5 85 8d e8 b4 b9 e8 af 95 e7 94 a8。
- 2026-12-02 集成时再次运行，结果一致。

## 未验证项

- 扫描与轨迹数字只在 Torch 2.9.1 CPU（2 线程）上测得，未在其他 PyTorch 版本、线程数或 GPU 上复测。种子计数、长度扫描和 U-Net 消融都是教学设定，不代表一般结论；循环网络雅可比只在单一种子、初始化时测量，不代表训练后的行为。
- 正文没有链接到 `recurrent_jacobian.py`、`recurrent_length_sweep.py`、`gan_counterfactuals.py`、`gan_trajectory.py` 的路径，这几个脚本也不在章末代码中，读者目前只能从仓库找到它们；需由章节作者在正文或图注中补出处。
- 浏览器内渲染（390/1280 宽度、Prism 高亮、KaTeX）本轮没有截图复查；SVG 只经 rsvg-convert 目检。
- 第 6、7 篇等其他运行器（part_f、part_g 等）不在本轮范围，未重跑。

---

# 语言与推荐深入案例（2026-11-29）

- 新增 4.13 GPT-2、4.14 DeepSeek-V3、4.15 DLRM、4.16 SASRec，保留既有章号与链接。各章有本地图、正文引用、短片段与可下载的完整程序。
- 比对 GPT-2、DeepSeek-V3、DLRM、SASRec 的作者实现。DeepSeek-V3 读取官方 671B 配置；R1 的版本关系依据官方报告 §2.2–2.4。部分论文站点的正文在环境内无法直接访问。
- Python 3.12、Torch 2.9.1+cpu、Transformers 4.57.3。架构运行器 15 项均通过。四个新增例子使用随机小配置或合成张量，未下载真实模型权重。
- DeepSeek-V3 的 40960 与 576 为官方配置的逻辑缓存元素账本，实验验证 MLA 代数和路由结果，没有测整机显存、带宽或真实吞吐。
- 90 个 HTML 页面、2639 个本地链接及锚点、163 段源码片段、58 份完整程序、168 条正文与章末互联的文献通过校验。以 Chromium 在 390 与 1280 像素宽度检查四章目录、图示、引用跳转、高亮和横向溢出。

```text
gpt2 PASS: tied embeddings, shifted CE, causality and cache offsets
deepseek_v3 PASS: MLA cache 40960->576 elements; group routing
dlrm PASS: sum-pooling, triangle interaction and sparse lookup gradients
sasrec PASS: shifted positives, padding/causality, sampled loss and candidate scoring
All fifteen architecture experiments passed; no pretrained checkpoints.
```

---

# 新章改写与编号统一（2026-11-29）

- 对照原书从小例子展开的写法，改写 23 章的导语与正文。沿手算例子引出模型和损失，并在后文回到同一例子解释代码、图表及应用边界。
- 阅读 CLIP（§2.2、图 3）、Improved DDPM（§3.1）、On Calibration of Modern Neural Networks（§2、§4）和 DAgger（§3）的 PMLR 版本。对照 DiT、Mamba、AlphaFold 3、NeuralOperator、openpi 与 DPO 的官方实现，以及前次留存的 autoresearch 和 GEPA 一手材料。部分论文站点限制了直接访问。
- 81 章和正文节号改为“篇.章.节”。Part A 的历史导读是 1.1，Part C 的线代预备章是 3.1，篇首导读和结语沿用独立页面。同步检查目录、双向导航、正文和图号引用，以及旧链接和锚点。
- 86 个 HTML 页面、2390 个本地链接及锚点、299 个本地 HTTP 资源和 1383 处公式检查通过。266 个代码块内容逐一与上版一致，148 段片段及 54 份完整程序仍从源码生成。

---

# 近期四次提交的内容审阅（2026-11-29）

- 审阅 e2ab144、f93cfdb、56a9bbf 和 f90cfa8 的新增及改写内容。在原章节补充 SSM/SSD、Delta 更新、DiT 方差与引导、科学模型主干、动作接口、外层选择和损失推导。
- 修正 DiT 的章节指向，以及对损失入口、奖励效果和 PPO 裁剪的过强表述。为科学模型、机器人和学习目标补充原论文及各引用对应的概念。
- 新增六张图并检查标签与数据：SSM 历史权重、热方程频率衰减、贪心搜索低谷、GEPA 的 Pareto 教学例子、加权 BCE 最优输出和 GAN 梯度。
- 86 个 HTML 页面、2390 个本地链接及锚点、299 个可读取的本地 HTTP 资源、1368 处 KaTeX 公式和 266 个高亮代码块检查通过。生成幂等，148 段片段与 54 份完整源码核对通过。
- 新增数值例子已复算。本轮改动为正文、图和引文，实验源码未改。部分外部论文站点在当前环境返回 403，未完成所有新增外链的在线访问验证。

---

# Part F 学习目标与损失函数（2026-11-29）

- 全书扩展为六篇；新增 F1–F11，五个部分依次覆盖目标基础、预测、关系与表示、生成、奖励偏好与复合目标。
- 11 张本地 SVG，包括残差损失曲线、有效位置掩码、InfoNCE 候选矩阵、下一 token 移位、时间权重、PPO 代理曲线与梯度冲突；另外几章使用有具体语义的流程图。
- 29 段同源短代码、11 份中文注释完整程序。代码生成器支持仓库根路径，原 Part B 路径保持兼容；旧章节生成结果未变。
- 实际运行全部 11 个 Part F CPU 程序，均通过。没有修改或重复执行先前 43 个训练/机制实验。
- 86 HTML pages; 2382 local links/anchors; 293 unique local resources; 148 source-derived snippets; 54 complete programs; six-part reading chain.
- 266 个高亮代码块还原后与源码一致；1364 处公式通过本地 KaTeX 严格解析。
- 293 个页面直接引用资源返回非空本地 HTTP 200；SVG XML、生成幂等、Python 编译与 diff 检查通过。
- 数值检查不代表模型任务效果：序列 bpb 仅换算假设字节数；ELBO 使用恒等解码与零观测；GAN/PPO/DPO 只检查给定张量的目标和梯度；没有下载模型、执行真实任务训练或报告生成/RL 成绩。

```text
objectives PASS: likelihood=CE; reduction scale; cost-sensitive threshold differs from probability fitting
classification PASS: stable BCE; focal scaling; positive weights; smoothed CE=entropy+KL
regression PASS: robust gradients; asymmetric quantiles; Gaussian scale term
structured PASS: masked gradients; empty Dice convention; energy/force composite gradients
ranking PASS: BPR/logistic equivalence; score-shift invariance; margin; candidate-set effect
contrastive PASS: InfoNCE as candidate CE; symmetric loss gradients; temperature entropy
sequence PASS: shifted targets; valid-token mean; zero padding gradients; nats/bits units
latent_adversarial PASS: analytic KL; reparameterized ELBO; distinct GAN gradient strengths
diffusion_flow PASS: epsilon/velocity and x0/epsilon error conversions; time weights matter
policy_preference PASS: advantage signs; PPO surrogate clipping; reference-relative DPO gradients
multiobjective PASS: opposing gradients cancel; scale changes compromise; stationarity is not per-task optimality
All eleven objective experiments passed; no pretrained models or empirical performance claims.
```

---

# 领域演进与 Loop 位置更新（2026-11-29）

- Loop Transformer 移入 Part B 第九部分，显示 B22；SSM/Linear Attention 顺延 B23/B24。原稳定 URL 保留。
- Part D 改为“领域模型的演进”，D1–D6 为既有六领域；新增 D7 AI4S 分子/结构、D8 AI4S 连续场/天气、D9 具身机器人；深入案例为 D10–D12。
- 新增三个 CPU 机制实验，实际执行通过；旧 40 个程序未修改，本次不重复训练。
- 75 HTML pages; 2174 local links/anchors; 259 unique local resources; 119 source-derived snippets; 43 complete programs; five-part reading chain.
- 215 highlighted blocks preserve source; 1340 formulas render.
- 259 个页面引用资源返回非空本地 HTTP 200；SVG、生成幂等、Python 编译和 diff 检查通过。
- 分子实验只验证对称性与导数关系；连续场只验证周期热方程及谱乘子；具身实验只有二维合成动作与解析重规划。没有真实科学精度、天气质量、机器人成功率或预训练模型声明。

```text
ai4s_molecules PASS: energy rigid-motion/permutation invariance; force equivariance; zero total force (not physical accuracy)
scientific_fields PASS: spectral solution on two grids; physical-parameter and learned-multiplier gradients (not full neural-operator validation)
embodied PASS: held-out toy action-chunk MSE 0.2725->0.0005; execute-first/replan (not robot success rate)
All three AI4S/embodied mechanism experiments passed; no pretrained models or hardware actions.
```

---

# SSM / Linear Attention / Diffusion Transformer 更新（2026-11-29）

- 新增 B22 SSM/Mamba、B23 Linear Attention/Delta；Part B 第十部分单列序列计算方法，并讨论其与生成目标的组合。
- B21 明确命名 Diffusion Transformer（DiT），保留原 adaLN 实验，新增完整合成噪声训练与反向采样程序。
- 专题运行入口包含 11 项实验，已执行通过。随后修正完整 DiT 的末态噪声日程与时间覆盖，并单独复测该程序通过；下方该行使用最终输出。基础 17 项和领域 12 项源码未改，本次没有重复训练。
- SSM：固定系数递推与卷积等价、读取梯度、简化选择性状态携带和未来隔离。
- Linear attention：正核矩阵/递推等价、Q/K/V 梯度、分块状态与单位键的 Delta 校正。
- DiT：独立合成 epsilon MSE 0.9669→0.2039，完整反向链数值有限；不是图像质量或生成收敛证据。
- 72 HTML pages; 2118 local links/anchors; 250 unique local resources; 107 source-derived snippets; 40 complete programs; five-part reading chain.
- 197 highlighted blocks preserve source; 1339 KaTeX formulas.
- 250 个页面直接引用的本地资源全部返回非空 HTTP 200；SVG 解析、生成幂等和 Python 编译通过。
- `git diff --check`：通过。没有运行真实 Mamba、FLA 高效内核或预训练 DiT 检查点，没有新增真实任务性能声明。

```text
unet PASS: skip concatenation, restored resolution, gradients in both paths
diffusion PASS: closed-form noising, oracle reconstruction, epsilon loss, reverse-step dimensions
flow_matching PASS: path endpoints, conditional velocity gradient, reverse-time oracle integration
dit PASS: latent patches, position/time conditioning, zero-gated identity, unpatchify, modulation gradients
diffusion_transformer PASS: synthetic epsilon MSE 0.9669->0.2039; complete reverse chain finite (not image quality)
ssm PASS: recurrent=convolution; read gradients; selective state carry; causality
linear_attention PASS: matrix=recurrent; Q/K/V gradients; chunk state; delta correction
loop_transformer PASS: tied/untied forward, summed shared gradients, parameter-count distinction
llama PASS: real tiny Llama, RMSNorm, SwiGLU, internally shifted causal loss
qwen PASS: real dense/MoE configs, per-head Q norm, router axes/top-k, causal gradients
rankmixer PASS: parameter-free head routing, preserved values, fixed-slot FFN gradients
All eleven architecture experiments passed; no pretrained checkpoints.
```

---

# Part E 整理与验证（2026-11-29）

- 学习独立成 Part E，八章 E1–E8；原梯度、知识与强化学习分别为 E2–E4，稳定文件名保留。
- 新增反馈总览、autoresearch、GEPA、嵌套优化、反馈失效五章与五张 SVG。Part C 现为六部分、C1–C24。
- 两个框架的一手资料均按固定提交读取，范围与教学例子见 `examples/part_e/SOURCES.md`。
- 五篇目录与完整双向阅读链通过；70 个 HTML 页面、2069 个本地链接/锚点、243 个页面直接引用的资源检查通过，并实际返回非空本地 HTTP 200；E1、E2、E6 正文内容核对通过。
- 96 段短代码和 37 份完整源码保持同源；本次没有修改可运行模型实验，没有重复执行其训练。
- 全书 1333 处公式通过仓库 KaTeX 严格解析；SVG 均可按 XML 解析。
- A/B/C 的 Pareto 数值示例已核对，未把它当作 GEPA 实测结果。
- 未运行真实 autoresearch/GEPA 系统，未调用其代理或模型，没有新增性能声明。

---

# 本版验证记录

日期：2026-11-29；Linux CPU，Python 3.12、Torch 2.9.1+cpu、Transformers 4.57.3、NumPy 2.3.5、scikit-learn 1.7.2。

## 实际执行

- 基础课程 17 项、生成/具体架构专题 8 项、领域实验 12 项，合计 37 项 CPU 程序均通过。
- 注释与 Black 排版后，对旧实验移除 docstring 的 AST 比较，运行逻辑保持不变；修改过的运行清单单独执行。
- `compileall`：全部 Python 文件通过。
- 四篇目录、前后双向导航、章内锚点、HTML 标签、SVG XML：通过。
- 65 HTML pages; 2015 local links/anchors; 233 unique local resources; 96 source-derived snippets; 37 complete programs; four-part reading chain.
- 180 code blocks preserve source after highlighting; 18330 syntax tokens; 1330 KaTeX formulas.
- 233 个页面直接引用的本地资源经本地 HTTP 检查，均返回非空 200。
- 片段与完整代码同源检查：96 个短片段及 37 份完整程序均与源文件逐字对应（短片段只移除外围缩进）。
- 生成器重复执行时 HTML/SVG 哈希不变。
- Part B 不含“横向混合/纵向混合”的先修术语。
- `git diff --check`：通过。

## 结论范围

PASS 包括数值、形状、梯度、访问隔离或指定合成任务，不代表所有模型获得真实任务能力。GAN 只验证更新路径，不保证生成收敛；VAE 主要验证重参数化/KL；随机 Llama/Qwen 只验证实际库实现的模块接口。RankMixer 是机制教学版，不复现工业 AUC。

真实预训练权重、GPU 性能、完整大型工程、线上推荐指标、浏览器截图与 GitHub Pages 远端部署均未在本版验证。Prism 的语法引擎与页面资源接入已检查，不等于完成浏览器视觉截图测试。Part A 当前是一份六节历史科普导读。

## 基础实验 17 项

```text
x = [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
reshape(3,2) = [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]
transpose = [[0.0, 3.0], [1.0, 4.0], [2.0, 5.0]]
broadcast x+bias = [[10.0, 21.0, 32.0], [13.0, 24.0, 35.0]]
sum over columns = [3.0, 12.0]
matrix product = [[2.0, 3.0], [8.0, 9.0]]
tensors PASS: values, axes, views, broadcasting, reductions, matmul, indexing
layout PASS: strides, storage, broadcast gradients, batched contraction, repeated indices
autograd PASS: analytic derivative; accumulation; detach; VJP; MSE 1.5850->1.2894
mlp PASS: XOR probabilities [0.0006410356727428734, 0.9996815919876099, 0.9991188645362854, 0.0006741975666955113] ; affine composition
training PASS: train/eval behavior, correctly weighted accumulation, clipping
horizontal-edge response = [3.0, 3.0, 3.0, 3.0]
convolution PASS: local edge; unfold equivalence; output size; depthwise isolation; gradients
cnn_resnet PASS: projected shortcut, freezing, interior translation equivariance
recurrent PASS: manual unroll; future isolation; delayed-bit accuracy=1.0000
sequences PASS: packed/individual agreement, valid-token loss, gradients
autoencoder PASS: 3->1->3 reconstruction MSE=0.00059; VAE reparameterization/KL gradients (untrained)
vae PASS: stochastic samples, analytic KL, reparameterized gradients, deterministic decoding
gan PASS: detached D update; gradient through frozen D to G; sample mean=3.727, std=1.000 (not a convergence test)
gan_diagnostics PASS: mode collapse counterexample; gradient-penalty path
first-head causal weights = [[1.0, 0.0, 0.0, 0.0], [0.4369288384914398, 0.5630711317062378, 0.0, 0.0], [0.20600703358650208, 0.5133594274520874, 0.2806336283683777, 0.0], [0.08489450812339783, 0.7315819263458252, 0.02571691945195198, 0.15780673921108246]]
attention PASS: normalized rows; explicit=SDPA; mask semantics; future isolation; Q/K/V gradients
multihead PASS: split/merge equivalence; cross-attention axes; query gradients
transformer PASS: pre-norm causal decoder; shifted loss; future isolation; synthetic NLL 1.8305->0.0390
/workspace/.venvs/thinking-partb/lib/python3.12/site-packages/torch/nn/modules/transformer.py:392: UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.self_attn.num_heads is odd
  warnings.warn(
transformer_tasks PASS: selected-token MLM loss; encoder-decoder target causality
All seventeen foundation lessons passed; no external data or checkpoints.
```

## 专题实验 8 项

```text
unet PASS: skip concatenation, restored resolution, gradients in both paths
diffusion PASS: closed-form noising, oracle reconstruction, epsilon loss, reverse-step dimensions
flow_matching PASS: path endpoints, conditional velocity gradient, reverse-time oracle integration
dit PASS: latent patches, position/time conditioning, zero-gated identity, unpatchify, modulation gradients
loop_transformer PASS: tied/untied forward, summed shared gradients, parameter-count distinction
llama PASS: real tiny Llama, RMSNorm, SwiGLU, internally shifted causal loss
qwen PASS: real dense/MoE configs, per-head Q norm, router axes/top-k, causal gradients
rankmixer PASS: parameter-free head routing, preserved values, fixed-slot FFN gradients
All eight architecture experiments passed; no pretrained checkpoints.
```

## 领域实验 12 项

```text
classic_tabular PASS: held-out accuracy {'linear': 0.65, 'mlp': 0.97, 'tree': 0.9433} ; field-attention gradients (untrained)
tabular PASS: context permutation; query isolation; label sensitivity=0.1041
classic_timeseries PASS: chronological test MAE {'last': 0.6211, 'seasonal': 0.0242, 'ar': 0.018, 'gru': 0.1779, 'tcn': 0.0676} ; TCN future isolation
timeseries PASS: held-out synthetic MAE=0.0366; last-value MAE=0.2828
classic_vision PASS: held-out stripe accuracy {'cnn': 1.0, 'resnet': 1.0} ; residual shortcut; frozen-feature gradients
vision PASS: patch projection; ViT tokens; frozen backbone; prompt and flow gradients; reverse integration
classic_language PASS: bag accuracy=1.0000; order invariance; GRU causality; synthetic NLL 1.8266 -> 0.0390
language PASS: causality; KV-cache; shifted-label loss=4.1079; sparse expert gradients
classic_recommendation PASS: FM identity; two-tower gradients; target-sensitive DIN; SASRec causality/loss
recommendation PASS: causality; next-item gradient; valid semantic prefixes; collision candidates=[0, 1, 4, 13, 15, 17, 18, 20]
classic_multimodal PASS: held-out complementary-task accuracy {'early': 0.9767, 'late_linear': 0.5233, 'gated': 0.9567}
multimodal PASS: contrastive loss; independent CLIP encoders; gradients in both type-routed experts
All twelve offline experiments passed. No pretrained checkpoints were evaluated.
```
