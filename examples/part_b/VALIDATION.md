# Part B 验证记录

## 2026-11-29：分部重排与基础课程

- Part B 为九部分：PyTorch、MLP、卷积、RNN、自编码器、GAN、注意力、Transformer、领域演进与现代模型。
- 新基础章节为第 28–36 章；先前六个领域章节完整保留并迁移为第 37–42 章；独立导读为 b-intro.html。
- `python examples/part_b/foundations/run_all.py`：九项基础实验完整执行通过；无外部数据或权重。
- 初次 Transformer 检查发现按步长采样遗漏部分语法起点；改用连续窗口覆盖所有起点后，单项与完整入口均通过，没有放宽断言。
- 十二项领域实验的 Python 源文件与上一提交相同，沿用下方此前验证结果；本次不重复报告为重新运行。
- `python -m compileall -q examples/part_b`：通过。
- 全书 HTML、链接与锚点、本地 HTTP、连续编号及双向阅读顺序：通过。
- 47 HTML pages; 1644 local links/anchors; 170 HTTP 200 resources; 21 embedded Python examples match; nine parts; full bidirectional chapter chain.
- 本地 Prism 1.30.0 Python/Bash 语法高亮：31 个代码块的高亮输出解码后与输入逐字一致，生成 8560 个语法 token。
- 67 处 Part B 公式用仓库 KaTeX 严格解析通过。
- `git diff --check`：通过。

```text
x = [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
reshape(3,2) = [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]
transpose = [[0.0, 3.0], [1.0, 4.0], [2.0, 5.0]]
broadcast x+bias = [[10.0, 21.0, 32.0], [13.0, 24.0, 35.0]]
sum over columns = [3.0, 12.0]
matrix product = [[2.0, 3.0], [8.0, 9.0]]
tensors PASS: values, axes, views, broadcasting, reductions, matmul, indexing
autograd PASS: analytic derivative; accumulation; detach; VJP; MSE 1.5850->1.2894
mlp PASS: XOR probabilities [0.0006410356727428734, 0.9996815919876099, 0.9991188645362854, 0.0006741975666955113] ; affine composition
horizontal-edge response = [3.0, 3.0, 3.0, 3.0]
convolution PASS: local edge; unfold equivalence; output size; depthwise isolation; gradients
recurrent PASS: manual unroll; future isolation; delayed-bit accuracy=1.0000
autoencoder PASS: 3->1->3 reconstruction MSE=0.00059; VAE reparameterization/KL gradients (untrained)
gan PASS: detached D update; gradient through frozen D to G; sample mean=3.727, std=1.000 (not a convergence test)
first-head causal weights = [[1.0, 0.0, 0.0, 0.0], [0.4369288384914398, 0.5630711317062378, 0.0, 0.0], [0.20600703358650208, 0.5133594274520874, 0.2806336283683777, 0.0], [0.08489450812339783, 0.7315819263458252, 0.02571691945195198, 0.15780673921108246]]
attention PASS: normalized rows; explicit=SDPA; mask semantics; future isolation; Q/K/V gradients
transformer PASS: pre-norm causal decoder; shifted loss; future isolation; synthetic NLL 1.8305->0.0390
All nine foundation lessons passed; no external data or checkpoints.
```

GAN 的 PASS 仅指更新路径和数值有限：当前生成均值 3.727、标准差 1.000 与目标 2、0.5 明显不同，不能称为分布收敛。VAE 只测试重参数化及 KL 梯度；XOR 只验证已知真值表，合成序列不代表自然语言泛化。

本次未执行真实预训练权重、完整大型工程、GPU 基准、浏览器截图或远端 Pages 部署。高亮已验证本地语法引擎和页面资源接入，不能据此声称完成了浏览器视觉截图检查。

---

## 先前领域实验记录（2026-11-28，原章节编号与页面数量仅对应当时版本）

# Part B 验证记录

日期：2026-11-28；平台：Linux CPU。

Python / Torch / Transformers / NumPy / scikit-learn：`3.12.14 2.9.1+cpu 4.57.3 2.3.5 1.7.2`。

## 已执行

- `python examples/part_b/run_all.py`：十二项经典与现代机制实验通过，不下载数据或权重。
- 语言经典示例新增词袋分类训练后，单独复跑该脚本通过；其余代码未变。下方合并记录使用最后一次语言输出。
- `python -m compileall -q examples/part_b`：通过。
- 全书 HTML 标签、链接、锚点、本地 HTTP 非空 200、SVG 解析：通过。
- 六个领域均为经典路线在先，基础模型扩展在后；小节编号连续，前后导航正常。
- 十二处正文 Python 源码与下载文件逐字一致。
- 34 处 Part B 数学公式经仓库 KaTeX 严格解析：通过。
- `git diff --check`：通过。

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

页面检查：38 HTML pages; 1504 local links/anchors; 148 unique nonempty HTTP 200 resources; 12 embedded/downloadable sources match; 6 domains classic-first; sequential section numbers.

## 实验解释

- 表格线性、MLP、树使用相同拆分；字段注意力只检查梯度，不报告随机模型的预测成绩。
- 经典时序实验按时间切分，季节性与线性自回归在当前任务上优于 GRU、TCN。复杂结构不必然更优。
- 经典时序与原有 patch 时序使用不同生成任务，不能直接跨脚本比较 MAE。
- CNN/ResNet 的条纹任务、词袋分类、GRU 字符过程与融合任务均为合成教学数据，不代表真实业务表现。
- 推荐经典示例检查 FM、双塔、DIN、SASRec 机制，没有真实目录的 Recall/NDCG 评测。

## 尚未执行

- `pretrained.py` 全部真实检查点：未下载、未运行，不报告其任务性能。
- SAM、DiT、HSTU、BAGEL 等官方完整训练/推理工程与 GPU 基准。
- 浏览器交互与视觉截图；已完成 HTTP、HTML、SVG 与 KaTeX 检查。
- GitHub Pages 远端部署；本地验证不证明远端部署完成。
