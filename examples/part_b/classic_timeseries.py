"""按时间划分窗口，比较朴素、自回归、GRU 和因果卷积。"""

import math
import torch
from torch import nn


class GRUForecast(nn.Module):
    def __init__(self, horizon=3):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.rnn = nn.GRU(1, 16, batch_first=True)
        self.head = nn.Linear(16, horizon)

    def forward(self, x):
        """把时间维逐步压进隐藏状态，再一次输出多个未来值。"""
        _, state = self.rnn(x.unsqueeze(-1))
        return self.head(state[-1])


class CausalTCN(nn.Module):
    def __init__(self, horizon=3):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv1d(1, 16, 3), nn.Conv1d(16, 16, 3, dilation=2)]
        )
        self.head = nn.Linear(16, horizon)

    def states(self, x):
        """左侧补齐保证因果性，返回每个时间位置的隐藏状态。"""
        h = x[:, None]
        for conv in self.convs:
            left = (conv.kernel_size[0] - 1) * conv.dilation[0]
            h = torch.relu(conv(nn.functional.pad(h, (left, 0))))
        return h.transpose(1, 2)

    def forward(self, x):
        """读取最后位置的因果卷积状态，直接输出整个未来窗口。"""
        return self.head(self.states(x)[:, -1])


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    t = torch.arange(800).float()
    series = (
        torch.sin(t * 2 * math.pi / 12) + 0.001 * t + 0.02 * torch.randn(800)
    )
    # Every training target is before cutoff 500; all test contexts start at 600.
    # 所有训练目标在截止点前；测试使用更晚的时间窗口。
    windows = series.unfold(0, 27, 1)
    train, target = windows[:474, :24], windows[:474, 24:]
    test, truth = windows[600:, :24], windows[600:, 24:]
    mean, scale = series[:500].mean(), series[:500].std()
    train, target, test = (
        (train - mean) / scale,
        (target - mean) / scale,
        (test - mean) / scale,
    )
    # Linear autoregression with bias, fitted on training windows only.
    # 线性自回归同时输出多个未来距离；最后一列是截距。
    design = torch.cat([train, torch.ones(len(train), 1)], -1)
    coef = torch.linalg.lstsq(design, target).solution
    predictions = {
        "last": test[:, -1:].expand(-1, 3),
        "seasonal": test[:, -12:-9],
        "ar": torch.cat([test, torch.ones(len(test), 1)], -1) @ coef,
    }
    # 同一窗口上训练 GRU 和 TCN；不要预设深度模型必胜。
    for name, model in [("gru", GRUForecast()), ("tcn", CausalTCN())]:
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(100):
            loss = nn.functional.mse_loss(model(train), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            predictions[name] = model(test)
        if name == "tcn":
            changed = test.clone()
            changed[:, 12:] += 100
            torch.testing.assert_close(
                model.states(test)[:, :12], model.states(changed)[:, :12]
            )
    mae = {
        k: (p * scale + mean - truth).abs().mean().item()
        for k, p in predictions.items()
    }
    assert mae["ar"] < mae["last"]
    print(
        "classic_timeseries PASS: chronological test MAE",
        {k: round(v, 4) for k, v in mae.items()},
        "; TCN future isolation",
    )


if __name__ == "__main__":
    main()
