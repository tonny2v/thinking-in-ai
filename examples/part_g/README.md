# 第 7 篇　泛化与评测

在仓库根目录用 Python 3.10 及以上版本运行前八章。下列十个程序只用标准库。

```bash
python examples/part_g/run_all.py
```

## 通用评测方法

| 章节 | 程序 | 可以核对什么 |
| --- | --- | --- |
| 7.1 | [protocol.py](protocol.py) | 同样四条误差，逐读数与逐站点平均可以得出不同结论 |
| 7.2 | [split_design.py](split_design.py) | 训练只收按时结算的标签，测试只用出分时可读的特征 |
| 7.3 | [metrics.py](metrics.py) | 用同一组预测比较 MAE、RMSE、大误差和告警代价 |
| 7.4 | [uncertainty.py](uncertainty.py) | 在同三个测站比较两套模型，用 27 种有序重抽复算平均差 |

## 应用

| 章节 | 程序 | 可以核对什么 |
| --- | --- | --- |
| 7.5 | [exposure.py](exposure.py) | 逆倾向、双重稳健估计与权重集中程度 |
| 7.6 | [splits.py](splits.py)、[subgroups.py](subgroups.py)、[paired.py](paired.py) | 在同一日志中换切分、换人群权重、按用户重抽 |
| 7.7 | [generation.py](generation.py) | 合并换序票，并用本地测试验证候选答案 |
| 7.8 | [experiment.py](experiment.py) | 另行模拟随机分配，按原分组计算第七天留存 |

[exposure_log.py](exposure_log.py) 用固定种子生成 112 条合成曝光。前四天每天 12 人，后四天每天 16 人。每人每天见到一件商品，日志记录商品类型、当次点击和展示小众商品的概率。入样前有无历史的标签保持固定。7.7 使用预设的评审判断。7.8 的留存来自新模拟的实验，与日志里的历史点击是两次观测。

单独运行时，把命令里的 `run_all.py` 换成表中的文件名。若下载到本地，请把章节列出的依赖放在同一目录。各章的论文、作者实现及核对范围见[研究笔记](../RESEARCH_G.md)。

## 7.9 模型推理

[inference.py](inference.py) 使用 PyTorch 2.9.1 CPU 和 Transformers 4.57.3，比较逐 token 重算前缀与复用 KV 缓存的结果。模型在本地随机初始化，运行时不下载权重或词表。

```bash
python examples/part_g/inference.py
```
