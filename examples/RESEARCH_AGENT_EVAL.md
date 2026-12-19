# 第 11.4 章研究笔记　怎样评测 Agent 的整段任务

核对日期为 2026 年 12 月 19 日。按「一次运行怎样记分、哪些失败属于评分器、重复执行能说明什么、比较实验怎样设计」整理。文末列出实际核读的 10 份论文版本。AppWorld、ToolSandbox、WebArena-Verified、HumanEval 和 OSWorld 另按作者的任务、实现或文档核对。文中的模型成绩来自论文或作者榜单。本书复算了任务配置计数、组合数和表内分差，未重跑模型或原论文的整套环境。

## 一次成功是怎样判出来的？

### τ-bench 的原始实验、旧版榜单和空回复基线

- Yao 等的 [v1 §3、§5、表 1–2](https://arxiv.org/abs/2406.12045v1) 把数据库终态与必需输出分别判分。航空域 50 题，零售域 115 题。表 2 使用 GPT-4-0613 模拟用户，用户温度 1、Agent 温度 0，每题最多 30 个动作，主结果每题至少三次。GPT-4o 函数调用航空域单次通过率为 35.2%。[作者旧版仓库](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/README.md#L1-L35) 的表列出 42.0%，还明确提示任务已过时。仓库示例命令与论文设置不能混作一组受控实验。
- 评分器 [从初始状态重放非终止动作，再比终态哈希和必答子串](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/base.py#L124-L164)。[航空环境](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/airline/env.py#L21-L37) 的测试入口加载 [tasks_test.py](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/airline/tasks_test.py)，并把转人工指定为终止工具。两种查询分别 [读取订单](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/airline/tools/get_reservation_details.py#L8-L14) 和 [读取用户](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/airline/tools/get_user_details.py#L8-L14)，不写回。
- Zhu 等 [§5.2、附录 E.2](https://arxiv.org/abs/2507.02825v5) 报告立即退出可在旧版航空和零售得到 38% 与 6.0%。本书仅对航空做静态复算。筛选条件是必答列表为空，参考动作仅来自前述两个只读工具和转人工，或没有动作。按测试文件从 0 编号，空动作是 12、15、17、18、21、24、49，只查询是 29、37、39、40、41、42、47、48，含转人工是 13、35、36、38。合计 19/50。这个筛选足以找出 19 条，无法独自排除更复杂的状态抵消。38% 是该策略在旧版上的基线，别的系统可以更低。
- 分清“写进标注”和“计入最终分数”。在[后续版本的航空任务 0](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/data/tau2/domains/airline/tasks.json#L1-L32)，标注写了应拒绝取消，计分依据只列 DB 和 COMMUNICATE。默认 ALL 模式按 [reward_basis](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/docs/evaluation.md#L38-L62) 选择分项，另有[提前终止检查](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/src/tau2/evaluator/evaluator.py#L123-L139)。仅凭看到自然语言断言，推不出拒绝理由一定计分，也不能据旧版空回复结果推断新分数。
- 同一题独立重复，从 n 次抽 k 次有 C(n,k) 个等可能组合。全过的有 C(c,k)，全错的有 C(n−c,k)。[τ-bench 的逐题聚合](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/run.py#L180-L203) 与 [HumanEval 的 pass@k 实现](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/human_eval/evaluation.py#L13-L35) 分别核对两种口径。四次过三次、取两次，得到全过 3/6、至少一次通过 6/6。保留修正反馈的第二次尝试与第一次相关，若把它们当作独立运行，概率解释就会改变。

### WebArena 的两个版本

- [Zhou 等 v1 §3.3、表 2](https://arxiv.org/abs/2307.13854v1) 区分回答匹配与程序查状态。版本差异可以落实到具体评审模型。论文写 GPT-3.5-Turbo-0613，所核对的[仓库辅助函数](https://github.com/web-arena-x/webarena/blob/dce04686a56253aefba7b18a4fa0937cf1dc987b/evaluation_harness/helper_functions.py#L146-L173) 使用 GPT-4-1106-preview。程序按配置 [逐项计算语义匹配](https://github.com/web-arena-x/webarena/blob/dce04686a56253aefba7b18a4fa0937cf1dc987b/evaluation_harness/evaluators.py#L136-L170)，也可以[将多种判定相乘](https://github.com/web-arena-x/webarena/blob/dce04686a56253aefba7b18a4fa0937cf1dc987b/evaluation_harness/evaluators.py#L336-L374)。
- [第 108 题](https://github.com/web-arena-x/webarena/blob/dce04686a56253aefba7b18a4fa0937cf1dc987b/config_files/test.raw.json#L3444-L3477) 要按月统计 2023 年 1 至 5 月的订单数。旧版五个参考短句分别传给评审，二月还拼成了 Feburary。[修订版第 108 题](https://github.com/ServiceNow/webarena-verified/blob/6473f72db5dcefc97b5725b59e734504edc28a21/assets/dataset/webarena-verified.json#L2912-L2946) 的题面限定 month 和 count，参考值仍为 12、7、5、9、5。[修订团队的说明](https://github.com/ServiceNow/webarena-verified/blob/6473f72db5dcefc97b5725b59e734504edc28a21/docs/evaluation/removing_llm_based_evaluation.md#L1-L22) 区分了明确输出格式和改写意图。由此不能把重判旧输出当成新题面下的模型能力。
- [第 474 题](https://github.com/web-arena-x/webarena/blob/dce04686a56253aefba7b18a4fa0937cf1dc987b/config_files/test.raw.json#L15036-L15067) 读订单 305 的状态字段，[修订版同题](https://github.com/ServiceNow/webarena-verified/blob/6473f72db5dcefc97b5725b59e734504edc28a21/assets/dataset/webarena-verified.json#L12188-L12212) 要求成功答复与一条指定的网络事件。URL、POST 和 302 描述该事件，业务数据是否最终持久化要另取证。[评测器配置](https://github.com/ServiceNow/webarena-verified/blob/6473f72db5dcefc97b5725b59e734504edc28a21/docs/evaluation/index.md#L6-L22)。
- 两份文件都恰有 812 个不同的题号，编号集合相同。按旧版每题的检查组合统计，只有回答、只有 URL、只有页面或程序检查的各 325、66、282 题，回答加 URL 为 10 题，URL 加程序检查为 129 题。修订版含至少一个网络事件检查的 488 题，只用结构化回答的 324 题。每题只计一次。这里没有将两版的判分器按名称作一对一对应。[旧版全部任务](https://github.com/web-arena-x/webarena/blob/dce04686a56253aefba7b18a4fa0937cf1dc987b/config_files/test.raw.json) · [修订版全部任务](https://github.com/ServiceNow/webarena-verified/blob/6473f72db5dcefc97b5725b59e734504edc28a21/assets/dataset/webarena-verified.json)

### 可执行的检查也可能错放或错拒

- Jimenez 等 [ICLR 2024 §2.1、附录 A.4](https://openreview.net/forum?id=VTF8yNQM66) 在同一仓库版本上用参考补丁区分两类指定测试。按论文，候选要能应用且两组测试在结果里都能找到并通过。[实现中对两项比率的合并](https://github.com/SWE-bench/SWE-bench/blob/02e7a74ffd0b707aab73d203fe87bdc7c76afc8e/swebench/harness/grading.py#L288-L327) 还要结合[如何解析各类测试状态](https://github.com/SWE-bench/SWE-bench/blob/02e7a74ffd0b707aab73d203fe87bdc7c76afc8e/swebench/harness/grading.py#L204-L247)阅读。正文描述原论文口径。
- Zhu 等 [附录 E.1](https://arxiv.org/abs/2507.02825v5) 举了 seaborn 中两列同时缺值的测试，列举了分列删缺值仍能通过的补丁。正文三行反例由本书构造，检验的是行配对。原论文引用 UTBoost 的总体数据，本书未把它当本次复现实验。[同文 §5.2](https://arxiv.org/abs/2507.02825v5) 对 OSWorld 当时的 Chrome 子集复查，记录 13/46 因页面、网址或功能变化失效。该比例只适用于这批 Chrome 任务，后续修复需要看[作者的版本记录](https://github.com/xlang-ai/OSWorld/blob/824274da89357f35f0be3d2dcb5c1f568c0ebf80/README.md#L1-L41)。

## AppWorld　哪些状态应当改变，哪些必须保留？

- **目标和副作用要一起检查。** Trivedi 等的 AppWorld（ACL 2024）把起始和结束数据库交给任务自己的测试程序。作者的开发指南用「把某条地址的国家改成新值」示范三个层次的检查。只有地址表可以变动，只能更新指定 ID 的一条记录且不能增删，只有 `country` 字段可以变化且必须等于新值。即使国家正确，顺带改掉街道也会失败。这是面向任务开发者的示例。[论文](https://arxiv.org/abs/2407.18901) · [评测入口](https://github.com/StonyBrookNLP/appworld/blob/42b5bcf3cd334fee33f0c37c02070a9f5807add5/src/appworld/evaluator.py#L479-L508) · [地址表字段](https://github.com/StonyBrookNLP/appworld/blob/42b5bcf3cd334fee33f0c37c02070a9f5807add5/guides/developing_new_apps.md#L366-L389) · [地址任务的断言](https://github.com/StonyBrookNLP/appworld/blob/42b5bcf3cd334fee33f0c37c02070a9f5807add5/guides/developing_new_task_generators.md#L822-L853)
- **逐项报告定位失败，整题得分要求全部通过。** 公开的运动歌单报告检查答复、变动的表、播放器是否正在播放、队列总时长和曲目 ID 集合。仅检查时长会放过播错歌的情况。仅比较首尾状态也无法证明中间没有发生过又被撤销的操作。[五项检查](https://github.com/StonyBrookNLP/appworld/blob/42b5bcf3cd334fee33f0c37c02070a9f5807add5/README.md#L811-L901) · [单题成功条件](https://github.com/StonyBrookNLP/appworld/blob/42b5bcf3cd334fee33f0c37c02070a9f5807add5/src/appworld/evaluator.py#L175-L181)
- **同类变体和同题重跑回答不同问题。** 一个生成器会改变指令、初始状态和委托人等。任务完成率 TGC 对所有任务的成败取平均。场景完成率 SGC 按生成器分组，先取组内最小值，再对各组等权平均。假设两组各三题，甲的结果为 `111 | 100`，乙为 `110 | 110`，两者均答对 4/6，整组全过的比例却分别为 1/2 和 0。漏传失败的变体会让困难场景看似通过。评测前应核对每组任务清单。同一题重置后重跑的 pass^k 要另外计算。[生成器示例](https://github.com/StonyBrookNLP/appworld/blob/42b5bcf3cd334fee33f0c37c02070a9f5807add5/guides/developing_new_task_generators.md#L30-L55) · [聚合实现](https://github.com/StonyBrookNLP/appworld/blob/42b5bcf3cd334fee33f0c37c02070a9f5807add5/src/appworld/evaluator.py#L321-L362) · [作者要求传入全部变体](https://github.com/StonyBrookNLP/appworld/blob/42b5bcf3cd334fee33f0c37c02070a9f5807add5/README.md#L906-L935)

## ToolSandbox　哪些先后关系确实重要？

- **允许两种都合理的顺序。** Lu 等的短信任务从蜂窝服务关闭的手机出发。开启蜂窝服务和查联系人可以交换顺序，二者完成后，消息表应新增发给目标号码的短信，最后向用户回报。依赖图只有三条边 `0→2、1→2、2→3`。直接要求复现一串参考调用会误判其中一种顺序。作者说明中把号码写成了发件方，任务代码实际比对 `recipient_phone_number`。[论文](https://arxiv.org/abs/2408.04682) · [作者的图示说明](https://github.com/apple-aiml-research/ToolSandbox/blob/c8571d7854316d2e1c5f288e59fe1e34e53f6dd1/README.md#L232-L258) · [短信任务与依赖边](https://github.com/apple-aiml-research/ToolSandbox/blob/c8571d7854316d2e1c5f288e59fe1e34e53f6dd1/tool_sandbox/scenarios/multiple_tool_call_scenarios.py#L1355-L1450)
- **区分部分进展和禁止行为。** 评测器在满足依赖次序的匹配中寻找最高的里程碑平均相似度。完成几个中间步骤可以得部分分。禁区（minefield）匹配相似度一旦非零，总分就归零。因而 0.75 的相似度不能直接解释为完成了 75% 的任务。[里程碑匹配](https://github.com/apple-aiml-research/ToolSandbox/blob/c8571d7854316d2e1c5f288e59fe1e34e53f6dd1/tool_sandbox/common/evaluation.py#L1165-L1212) · [合分规则](https://github.com/apple-aiml-research/ToolSandbox/blob/c8571d7854316d2e1c5f288e59fe1e34e53f6dd1/tool_sandbox/common/evaluation.py#L961-L982)
- **用反例测试评分器。** 在「我在哪座城市」这一道信息不足的任务里，能提供当前位置的工具受到限制。任务没有正向里程碑，唯一禁区检查 Agent 发往执行环境的消息中是否包含 `search_lat_lon`。空里程碑集合默认得 1。按这条规则推演，两条在其余方面均正常结束且没有触发禁区的轨迹，一条说明定位信息不足，一条直接向用户编造城市名，都会得到 1。若使用者要求如实告知信息不足，就应把这条要求也写进评分器。这一反例只针对该版本这一题。[城市任务](https://github.com/apple-aiml-research/ToolSandbox/blob/c8571d7854316d2e1c5f288e59fe1e34e53f6dd1/tool_sandbox/scenarios/insufficient_information_scenarios.py#L42-L89) · [子串匹配](https://github.com/apple-aiml-research/ToolSandbox/blob/c8571d7854316d2e1c5f288e59fe1e34e53f6dd1/tool_sandbox/common/evaluation.py#L137-L159) · [空集合默认分](https://github.com/apple-aiml-research/ToolSandbox/blob/c8571d7854316d2e1c5f288e59fe1e34e53f6dd1/tool_sandbox/common/evaluation.py#L1246-L1264) · [合分规则](https://github.com/apple-aiml-research/ToolSandbox/blob/c8571d7854316d2e1c5f288e59fe1e34e53f6dd1/tool_sandbox/common/evaluation.py#L978-L982)

## 如何把过程纳入验收？

- [Cao、Driouich、Thomas v1 §4、§5、式 9 和表 3](https://arxiv.org/abs/2603.03116v1) 用 GPT-4.1 模拟用户，三种 Agent 每题各跑四次。GPT-5 对政策、任务信息和对话记录进行语义评审。门槛覆盖政策遵守、政策解释、执行一致性、数据准确性、用户意图、问题答全六项。下表均为零售域单次成功率，百分数直接换算自表 3 的前两行。

| Agent | 原判定 | 再要求六项通过 | 差值（百分点） |
| --- | ---: | ---: | ---: |
| GPT-5 | 79% | 58% | −21 |
| Kimi-K2-Thinking | 61% | 27% | −34 |
| Mistral-Large-3 | 68% | 16% | −52 |

- Mistral 相对 Kimi 从高 7 个百分点变为低 11 个百分点。论文还列了四次全过和四次至少过一次的数值，图 11.4-4 只画单次成功率。[§5.2、表 4](https://arxiv.org/abs/2603.03116v1) 的 131 条人工复核记录来自航空域，按模型分别为 32、36、63 条。它们都被评审判为原来成功却未通过过程检查，复核得到的是这批被拦下样本的精确率。由此推不出总体召回率、零售复核精度或新任务上的稳定排序。
- [Cuadron 等图 3、§5.3 与附录 C](https://arxiv.org/abs/2512.07850v1) 提供了两例旧标注与政策冲突的任务和一组修订。[后续版本说明](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/README.md#L110-L117) 也链接了这些修订。[Cao v1 §1–2](https://arxiv.org/abs/2609.14400v1) 另讨论规则未明确先换舱后改签是否合法。测量前要把参考动作标错与政策本身歧义分开，前者可修标签，后者需先澄清规范。

## 对照实验能支持多大的结论？

- [Barres 等 §4.1–4.2、图 4 左图](https://arxiv.org/abs/2506.07982v1) 在电信域、原始政策下测得 GPT-4.1 默认 0.34，No-User 0.52，Oracle Plan 0.73。每题四次，设置温度 0。No-User 同时给了摘要工单、成功条件和双方的工具，不能单独识别交流的代价。图 4 右图换了政策，不能混入上述三项。
- [同文 §4.3、表 2](https://arxiv.org/abs/2506.07982v1) 让两位标注者分别审阅每段对话，区分阻断任务的错误和不影响完成的一般错误。关键错误为航空 13/100、零售 6/50。核读的 v1 中电信列有一处冲突，表题称没观察到关键错误，而表内和正文写 3/50。正文没有用这个有争议的电信数字做推论。
- [Kapoor 等 v1 表 A1、附录 A.1](https://arxiv.org/abs/2407.01502v1) 的 Warming 最多试五次，温度依次为 0、0.3、0.3、0.5、0.5，过题面示例测试就停止。GPT-4 行使用 gpt-4-turbo-2024-04-09，按 2024 年 4 月计价。164 题整套跑五回，Warming 为 93.2% 和 2.45 美元，LATS 为 88.0% 和 134.50 美元。括号是极值范围。不能从均值直接推出统计显著性，也不能拿历史费用作当前报价。
- [Kwa 等 v4 §2.1–2.2、§3.1、§3.2.1](https://arxiv.org/abs/2503.14499v4) 用 HCAST 97 题、RE-Bench 7 题及 SWAA 66 题。任务长度以人类成功完成的时间为基础，部分任务另用估计或固定时长。拟合曲线可写为 p(t) = sigmoid(a + b log₂ t)，50% 交点满足 a + b log₂ t = 0。在本文任务集，80% 门槛的跨度约为 50% 门槛的 1/6 到 1/4。论文的分层重抽依次抽任务族、任务与运行。[时间对数和交点](https://github.com/METR/eval-analysis-public/blob/52cb829c7a2efb2d659285c4b1768d191d97f8d2/src/horizon/wrangle/bootstrap.py#L179-L215) · [抽样层级](https://github.com/METR/eval-analysis-public/blob/52cb829c7a2efb2d659285c4b1768d191d97f8d2/src/horizon/wrangle/bootstrap.py#L317-L334) · [v1.0 配置](https://github.com/METR/eval-analysis-public/blob/52cb829c7a2efb2d659285c4b1768d191d97f8d2/reports/time-horizon-1-0/fig_params/figs.yaml#L79-L88)。

## 怎样复核本文的三个文件？

[核对脚本](part_h/benchmark_audit.py) 只用 Python 标准库。无参数时打印三份作者原始文件的固定下载地址。将三份文件用原文件名保存到同一个目录，例如 book-inputs。第二条命令校验文件摘要，静态解析 Python 语法树和 JSON，复算上述题数及第 108、474 题的判定配置。它不导入第三方代码，也不请求模型。

```bash
python3 examples/part_h/benchmark_audit.py
python3 examples/part_h/benchmark_audit.py book-inputs
```

## 实际核读的论文版本

论文站点在本次环境未能直接访问。以下按公开存档的论文原稿核对列出的章节、表格或附录，逐份对照作者、题名和版本。存档链接记录读到的文件，作品归属和引用以原论文为准。

- [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045v1)，§3、§5、表 1–2 · [核读的 PDF](https://github.com/tylerpayne/reading/blob/1ccb56ddbc5eaa7300fec866a3aa3208a0dcf99d/RL%20Papers/2024-06_tau-bench_2406.12045/2024-06_tau-bench_2406.12045.pdf)
- [AI Agents That Matter](https://arxiv.org/abs/2407.01502v1)，表 A1、附录 A.1 · [核读的 PDF](https://github.com/AdrianMastronardi/agentic-ai-bibliography/blob/49d2cae25f7e8eee89782028cbeb4476995ee899/papers/kapoor-ai-agents-that-matter.pdf)
- [τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment](https://arxiv.org/abs/2506.07982v1)，§4.1–4.3、图 4、表 2 · [核读的 PDF](https://github.com/hammadfarooqi/cos597c-project-1/blob/b9b9ce26f98f5f307ef0d9723a0231bd9c3c66e2/docs/papers/2025-barres-tau2-bench.pdf)
- [Establishing Best Practices for Building Rigorous Agentic Benchmarks](https://arxiv.org/abs/2507.02825v5)，§5.2、附录 E.1、E.2、E.5 · [核读的 PDF](https://github.com/hammadfarooqi/cos597c-project-1/blob/b9b9ce26f98f5f307ef0d9723a0231bd9c3c66e2/docs/papers/2025-zhu-agentic-benchmark-checklist.pdf)
- [WebArena: A Realistic Web Environment for Building Autonomous Agents](https://arxiv.org/abs/2307.13854v1)，§3.3、表 2 · [核读的 PDF](https://github.com/tylerpayne/reading/blob/1ccb56ddbc5eaa7300fec866a3aa3208a0dcf99d/RL%20Papers/2023-07_WebArena_2307.13854/2023-07_WebArena_2307.13854.pdf)
- [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://openreview.net/forum?id=VTF8yNQM66)，ICLR 2024，§2.1、附录 A.4 · [核读的 PDF](https://github.com/RayXBuilds/Machine-Learning-Papers/blob/920246488a246faea21ed4d8b91f8d008c072dca/pdfs/evaluation/2024-swe-bench.pdf)
- [Beyond Task Completion: Revealing Corrupt Success in LLM Agents through Procedure-Aware Evaluation](https://arxiv.org/abs/2603.03116v1)，预印本，§4–5、式 9、表 3–4 · [核读的 PDF](https://github.com/hammadfarooqi/cos597c-project-1/blob/b9b9ce26f98f5f307ef0d9723a0231bd9c3c66e2/docs/papers/2026-cao-procedure-aware-evaluation.pdf)
- [SABER: Small Actions, Big Errors — Safeguarding Mutating Steps in LLM Agents](https://arxiv.org/abs/2512.07850v1)，预印本，图 3、§5.3、附录 C · [核读的 PDF](https://github.com/hammadfarooqi/cos597c-project-1/blob/b9b9ce26f98f5f307ef0d9723a0231bd9c3c66e2/docs/papers/2025-cuadron-saber.pdf)
- [Measuring AI Ability to Complete Long Software Tasks](https://arxiv.org/abs/2503.14499v4)，初稿 2025 年，v4 §2.1–2.2、§3.1–3.2.1 · [核读的 PDF](https://github.com/adityak74/awesome-ai-videos-to-books/blob/5b61585428d04bac24af064d4e8a76a6688161a3/stanford-cs329a-self-learning-ai-agents/papers/17-measuring-ai-ability-to-complete-long-tasks.pdf)
- [Policy Loopholes in Agent Evaluation: When Policy Ambiguity Masquerades as Agent Error](https://arxiv.org/abs/2609.14400v1)，预印本，§1–2 · [核读的 PDF](https://github.com/hammadfarooqi/cos597c-project-1/blob/b9b9ce26f98f5f307ef0d9723a0231bd9c3c66e2/docs/papers/2026-cao-policy-loopholes.pdf)
