# AI4S 与具身智能来源及验证范围

核对日期：2026-11-29。

- [AlphaFold 2](https://github.com/google-deepmind/alphafold)、[AlphaFold 3](https://github.com/google-deepmind/alphafold3)：不同对象和结构路线，不能合并为单一模型接口。
- [MACE](https://github.com/ACEsuit/mace)：高阶等变消息传递、机器学习势与预训练路线。教材的距离标量图不是 MACE 复现。
- [NeuralOperator](https://github.com/neuraloperator/neuraloperator)：函数空间映射与 FNO 类实现。教材用周期热方程的解析解生成监督对，拟合逐频率的谱乘子，并在新网格与未保留的频率上检验。
- [GraphCast / GenCast](https://github.com/google-deepmind/graphcast)：全球天气与概率预报路线；仓库还包括后续系统，正文按具体模型区分。
- [openpi](https://github.com/Physical-Intelligence/openpi)：π0 的 flow-based 动作、π0-FAST 自回归动作及 π0.5。ACT 与 Diffusion Policy 的项目链接在正文供继续阅读。

三个脚本使用 CPU 合成数据。晶体例子在正交晶胞上核对能量、解析力和中心差分，再测转动、原子重排与改换周期像。连续场例子比较已知谱解与数据拟合的一步算子，降水小例子分别给集合均值与阈值事件评分。具身例子从监督动作块走到闭环桌面仿真，检验偏离示范后的恢复、绕行与目标移动时的反应时间。论文中的科学基准和真实机器人性能需在各自的协议下评估。

- 晶体稳定性筛选使用同一套 DFT 参考凸包比较候选与竞争相。[Matbench Discovery](https://doi.org/10.1038/s42256-025-01055-1)
- 具身章节中示范聚合的原始设定见 Ross 等人的论文。[DAgger](https://proceedings.mlr.press/v15/ross11a.html)
