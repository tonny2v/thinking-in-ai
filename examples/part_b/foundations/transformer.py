"""从模块组装 pre-norm decoder，在合成序列上训练并检查因果性。"""

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, width=24):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(
            width, 3, dropout=0.0, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(width, 48), nn.GELU(), nn.Linear(48, width)
        )

    def forward(self, x):
        """输入输出均为 [批次, 时间, 隐藏维]；两次残差保持张量尺寸。"""
        mask = torch.ones(
            x.size(1), x.size(1), dtype=torch.bool, device=x.device
        ).triu(1)
        h = self.norm1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.ffn(self.norm2(x))


class TinyDecoder(nn.Module):
    def __init__(self):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.token, self.position = nn.Embedding(6, 24), nn.Embedding(32, 24)
        self.blocks = nn.Sequential(Block(), Block())
        self.final = nn.Sequential(nn.LayerNorm(24), nn.Linear(24, 6))

    def forward(self, ids):
        """把整数 token 和位置编码相加，输出每个位置的词表 logits。"""
        x = self.token(ids) + self.position(
            torch.arange(ids.size(1), device=ids.device)
        )
        return self.final(self.blocks(x))


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    model = TinyDecoder()
    # 连续窗口覆盖全部起点，避免抽样步长漏掉部分语法模式。
    windows = torch.tensor([1, 2, 3, 1, 2, 4] * 140).unfold(0, 13, 1)
    # 连续窗口覆盖语法的六种起点。
    # 步长为 4 会漏掉奇数起点，改变测试任务。
    train, test = windows[:120], windows[650:]
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)

    def nll(ids):
        # 手写 forward 不会内部移位，损失在这里显式错位。
        """把下一位置作为标签；只在此处移位并汇总损失。"""
        return nn.functional.cross_entropy(
            model(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten()
        )

    before = nll(test).item()
    # 手写 decoder 的损失在外部移位，只移位一次。
    for _ in range(100):
        loss = nll(train)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    # 测试窗口来自同一合成过程的后段，不是自然语言基准。
    model.eval()
    with torch.no_grad():
        after = nll(test).item()
        ids = test[:2, :-1]
        altered = ids.clone()
        altered[:, 5:] = 5
        torch.testing.assert_close(model(ids)[:, :5], model(altered)[:, :5])
    assert after < before / 2
    print(
        f"transformer PASS: pre-norm causal decoder; shifted loss; future isolation; synthetic NLL {before:.4f}->{after:.4f}"
    )


if __name__ == "__main__":
    main()
