# 第 11 篇　递归自我改进（RSI）

四个实验只用 Python 标准库，可以从仓库根目录运行。各章列出的论文成绩来自作者报告，下面的数字来自书中构造的输入。

| 章节 | 运行命令 | 可以核对的问题 |
| --- | --- | --- |
| [11.2 Harness](../../chapters/ch102.html) | `python examples/rsi/harness_selection.py` | 两条单位转换规则在开发月报都答对 4/4，调用较少的胜者到新月份只答对 2/4。 |
| [11.3 模型](../../chapters/ch103.html) | `python examples/rsi/model_feedback.py` | 固定验证器，给正确轨迹做一次监督更新，跟踪下轮采样概率及实际通过条数。 |
| [11.4 基础设施](../../chapters/ch104.html) | `python examples/rsi/infra_budget.py` | 点积的末项能否算对；给定的内核加速如何折算到整轮，多少次使用能收回一次性成本。 |
| [11.5 跨代评测](../../chapters/ch105.html) | `python examples/rsi/proposer_eval.py` | 每任务给 1、3、8 次提议机会，分别比较两种搜索次序的成功数和实际调用数。 |

研究笔记记录了源码版本、论文报告的比较条件及核验范围。[第 11 篇研究笔记](../RESEARCH_K.md)
