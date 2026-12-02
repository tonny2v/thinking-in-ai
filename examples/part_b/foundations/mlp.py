"""用两层感知机学习 XOR；同时验证没有非线性时仿射层可合并。"""

import torch
from torch import nn


class XORModel(nn.Module):
    def __init__(self, width=8):
        """定义本模型使用的参数与子模块；width 是隐藏单元数，输入输出约定见 forward。"""
        super().__init__()
        self.hidden = nn.Linear(2, width)
        self.output = nn.Linear(width, 1)

    def forward(self, x):
        """输入 x 为 [批次, 2]；隐藏层重组特征，输出每条样本的二分类 logit。"""
        return self.output(torch.relu(self.hidden(x))).squeeze(-1)


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    # 四个输入覆盖 XOR 真值表；这不是独立测试集。
    x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = torch.tensor([0.0, 1.0, 1.0, 0.0])
    model = XORModel()
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    # 训练时直接给损失 logits，避免重复 sigmoid。
    for _ in range(400):
        model.train()
        logits = model(x)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    # 评估模式与不记录梯度是两件事，预测时同时设置。
    model.eval()
    with torch.inference_mode():
        probabilities = model(x).sigmoid()
    assert torch.equal((probabilities > 0.5).float(), y)
    # 去掉中间非线性后，权重和偏置能合成为一层。
    a, b = nn.Linear(2, 5), nn.Linear(5, 1)
    composed = nn.functional.linear(
        x, b.weight @ a.weight, b.weight @ a.bias + b.bias
    )
    torch.testing.assert_close(b(a(x)), composed)
    print(
        "mlp PASS: XOR probabilities",
        probabilities.tolist(),
        "; affine composition",
    )


if __name__ == "__main__":
    main()
