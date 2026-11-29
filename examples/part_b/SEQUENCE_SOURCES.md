# 高效序列与生成专题来源

核对日期：2026-11-29。所读一手资料包括：

- [Mamba 原论文](https://arxiv.org/abs/2312.00752)与[官方 README](https://github.com/state-spaces/mamba)：选择性状态与硬件感知实现；本章不将简化标量状态称为完整 Mamba。
- [Mamba-2/SSD](https://arxiv.org/abs/2405.21060)与[最小 SSD 代码](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/ssd_minimal.py)：特定结构与分块计算，不推广为任意 softmax attention 的等价。
- [Transformers are RNNs](https://arxiv.org/abs/2006.16236)：核注意力的递推组织；教材 ELU+1 是指定正核，不声称精确 softmax。
- [Gated Delta Networks](https://arxiv.org/abs/2412.06464)及[FLA 官方变体与实现](https://github.com/fla-org/flash-linear-attention)：区分累加、门控与误差校正。
- [DiT](https://arxiv.org/abs/2212.09748)及[官方 models.py](https://github.com/facebookresearch/DiT/blob/main/models.py)：latent patch、时间/类别调制与 adaLN-Zero。
- [DDPM](https://arxiv.org/abs/2006.11239)：噪声目标与反向均值/方差。完整小实验复用此参数化，不声称复现论文规模与质量。

教学代码、卷积与递推等价实验、状态携带测试及合成高斯噪声训练由本书编写；实际执行结果见 VALIDATION.md。真实 checkpoint、GPU 吞吐、图像质量和官方训练复现未执行。
