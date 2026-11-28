# Part B 验证记录

日期：2026-11-28；平台：Linux CPU。

Python / Torch / Transformers / NumPy：`3.12.14 2.9.1+cpu 4.57.3 2.3.5`。

## 已执行

- `python examples/part_b/run_all.py`：六项实验通过，无数据和权重下载。
- `python -m compileall -q examples/part_b`：通过。
- `python examples/part_b/pretrained.py --help`：通过；不导入可选后端、不下载权重。
- 全书 HTML 标签嵌套、链接与锚点；本地 HTTP 非空 200；正文源码与下载文件一致性；SVG XML：通过。
- Part B 公式用仓库自带 KaTeX 严格解析：通过。
- `git diff --check`：通过。

```text
tabular PASS: context permutation; query isolation; label sensitivity=0.1041
timeseries PASS: held-out synthetic MAE=0.0366; last-value MAE=0.2828
vision PASS: patch projection; ViT tokens; frozen backbone; prompt and flow gradients; reverse integration
language PASS: causality; KV-cache; shifted-label loss=4.1079; sparse expert gradients
recommendation PASS: causality; next-item gradient; valid semantic prefixes; collision candidates=[0, 1, 4, 13, 15, 17, 18, 20]
multimodal PASS: contrastive loss; independent CLIP encoders; gradients in both type-routed experts
All six offline experiments passed. No pretrained checkpoints were evaluated.
```

页面检查：38 HTML pages; 1486 local links/anchors; 142 unique HTTP 200 resources; six embedded Python sources match; six SVGs parse; all Python files parse.

## 尚未执行

- `pretrained.py` 的全部六个真实检查点后端：未下载、未运行，不报告任务性能。
- SAM、DiT、HSTU、BAGEL 等官方完整工程及 GPU 基准：未执行。
- 浏览器交互与视觉截图：本次未执行；已执行 HTTP、HTML、SVG 与 KaTeX 检查。
- GitHub Pages 远端部署：提交推送后的外部步骤，不能由本地检查推断成功。

合成时间序列数字仅用于该固定任务与种子的教学验证，不能视为 TimesFM / Chronos 性能。
