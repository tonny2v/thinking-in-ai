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
