# 第 6 篇实验：样本与特征

本篇讨论模型能学到什么取决于拿到哪些样本、输入里写了哪些特征。十个小程序都在本地生成合成数据，固定随机种子，单线程 CPU 运行，不下载数据或权重。断言核对的是各章的机制性结论，不代表真实任务上的效果。

在仓库根目录运行（Python 3.10+，依赖见 `examples/part_b/requirements.txt`：torch、numpy、scikit-learn）：

```bash
python examples/data/run_all.py
```

| 章节 | 程序 | 核对内容 |
| --- | --- | --- |
| [6.1 样本从哪里来](../../chapters/ch116.html) | [distribution_shift.py](distribution_shift.py) | MAR 下按组逆概率加权纠偏、MNAR 下失效；BBSE 估计标签偏移；分类器两样本检验；协变量偏移的重要性加权与有效样本量 |
| [6.2 标签](../../chapters/ch117.html) | [label_noise.py](label_noise.py) | Cohen/Fleiss κ 与 Krippendorff α；已知与锚点估计转移矩阵的前向校正；置信学习找错标；Dawid–Skene 标签模型 |
| [6.3 样本权重与负采样](../../chapters/ch118.html) | [sample_weighting.py](sample_weighting.py) | 欠采样后的先验校正；难例挖掘的梯度集中与概率偏移；噪声分布幂次；批内负样本的 logQ 校正 |
| [6.4 增强与合成](../../chapters/ch119.html) | [augmentation.py](augmentation.py) | 保持与破坏标签的增强；CutMix 的面积校正；SMOTE 越界；自训练何时有效 |
| [6.5 预训练数据](../../chapters/ch120.html) | [dedup_contamination.py](dedup_contamination.py) | C4/Gopher 规则；MinHash + LSH 去重与 S 曲线；打包与文档注意力掩码；FIM 格式；13-gram 污染检测 |
| [6.6 后训练样本](../../chapters/ch125.html) | [posttrain_samples.py](posttrain_samples.py) | SFT 掩码；DPO 只依赖分差；GRPO 组内优势；重新分词；采样 token 的反向 KL 估计 |
| [6.7 特征编码](../../chapters/ch121.html) | [feature_encoding.py](feature_encoding.py) | 缩放对线性与树模型的影响；缺失指示变量；目标编码的泄露与 K 折；哈希碰撞率；词表截断与 OOV |
| [6.8 特征交叉](../../chapters/ch122.html) | [feature_crosses.py](feature_crosses.py) | 显式交叉与 FM 在未见组合上的差别；树叶子特征；交叉层与 MLP 拟合乘法；各结构参数量 |
| [6.9 特征泄露](../../chapters/ch123.html) | [feature_leakage.py](feature_leakage.py) | 时间窗口差一天的泄露；先选特征后交叉验证；训练–服务补缺值不一致 |
| [6.10 特征选择与归因](../../chapters/ch124.html) | [feature_attribution.py](feature_attribution.py) | 精确 Shapley 枚举与线性闭式解；相关特征下边际与条件置换重要性；零信号下不纯度重要性的偏差 |

单独运行时把命令中的 `run_all.py` 换成表中的文件名。
