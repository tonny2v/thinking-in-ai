# 第 10 篇　模型推理

| 章节 | 程序 | 核对内容 |
| --- | --- | --- |
| [10.1 解码](../../chapters/ch91.html) | [decoding.py](decoding.py) | 同一组 logits 在温度变化与 top-p 截断后的分布 |
| [10.2 缓存](../../chapters/ch92.html) | [kv_cache.py](kv_cache.py) | 用 GPT-2 比较逐步重算和复用 K/V 的 logits、输出编号及输入长度 |
| [10.3 调度](../../chapters/ch93.html) | [scheduling.py](scheduling.py) | 固定批次与逐步补位各用几轮，什么时候能完成每条请求 |
| [10.4 测试时计算](../../chapters/ch94.html) | 正文手算 | 用同一任务对比多数投票和带验证器的候选选择 |
| [10.5 vLLM](../../chapters/ch99.html) | [block_cache.py](block_cache.py) | 用父块做键，分别核对已匹配位置与本次可跳过前向的位置 |
| [10.6 SGLang](../../chapters/ch100.html) | [radix_prefix.py](radix_prefix.py) | 找最长公共前缀、拆边与页对齐 |
| [10.7 投机解码](../../chapters/ch126.html) | [speculative_decoding.py](speculative_decoding.py) | 用精确分数核对采样分布，再算接受长度与校验成本 |

在仓库根目录运行。前两个程序使用 PyTorch 2.9.1 CPU 和 Transformers 4.57.3，模型在本地随机初始化。调度与前缀查询脚本只用标准库。

~~~bash
python examples/inference/decoding.py
python examples/inference/kv_cache.py
python examples/inference/scheduling.py
python examples/inference/block_cache.py
python examples/inference/radix_prefix.py
python examples/inference/speculative_decoding.py
~~~

投机解码的一手来源、实现版本和评测条件见[研究笔记](../RESEARCH_SPECULATIVE.md)。

缓存与解码部分对照了 Transformers 的官方实现说明。小型 GPT-2 的逐步输入从 4、5、6 变为 4、1、1，各步 logits 在容差内相等。末步 K/V 缓存覆盖六个位置，逻辑大小为 2,304 字节。服务部分依据 vLLM、DistServe 的项目说明画出不同成本，延迟数字和批次都是构造例，未测生产服务时延。[缓存文档](https://github.com/huggingface/transformers/blob/main/docs/source/en/cache_explanation.md) · [生成策略](https://github.com/huggingface/transformers/blob/main/docs/source/en/generation_strategies.md) · [vLLM](https://github.com/vllm-project/vllm) · [DistServe](https://github.com/LLMServe/DistServe)
