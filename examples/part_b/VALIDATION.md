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
