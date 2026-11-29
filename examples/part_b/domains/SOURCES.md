# AI4S 与具身智能来源及验证范围

核对日期：2026-11-29。

- [AlphaFold 2](https://github.com/google-deepmind/alphafold)、[AlphaFold 3](https://github.com/google-deepmind/alphafold3)：不同对象和结构路线，不能合并为单一模型接口。
- [MACE](https://github.com/ACEsuit/mace)：高阶等变消息传递、机器学习势与预训练路线。教材的距离标量图不是 MACE 复现。
- [NeuralOperator](https://github.com/neuraloperator/neuraloperator)：函数空间映射与 FNO 类实现。教材只有可核对的热方程谱解与小型谱乘子。
- [GraphCast / GenCast](https://github.com/google-deepmind/graphcast)：全球天气与概率预报路线；仓库还包括后续系统，正文按具体模型区分。
- [openpi](https://github.com/Physical-Intelligence/openpi)：π0 的 flow-based 动作、π0-FAST 自回归动作及 π0.5。ACT 与 Diffusion Policy 的项目链接在正文供继续阅读。

本版只读取一手材料，不下载上述预训练权重。分子例子验证能量不变性、力等变性和总力；物理场例子对照周期热方程解析解；具身例子在二维积分任务上监督拟合动作块，并用解析规划器单独检查重规划。没有真实科学精度、天气效果或机器人成功率声明。
