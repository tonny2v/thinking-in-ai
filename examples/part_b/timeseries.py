"""连续 patch 的因果预测教学模型；不使用 TimesFM/Chronos 权重。"""

import math
import torch
from torch import nn


class PatchForecaster(nn.Module):
    def __init__(self, patch=4, width=32):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.patch = patch
        self.embed = nn.Linear(patch, width)
        self.position = nn.Parameter(torch.randn(1, 64, width) * 0.02)
        block = nn.TransformerEncoderLayer(
            width, 4, 64, dropout=0.0, batch_first=True
        )
        self.decoder = nn.TransformerEncoder(
            block, 2, enable_nested_tensor=False
        )
        self.head = nn.Linear(width, patch)

    def forward(self, x):
        # x is past context only. Training targets must never enter these statistics.
        # 窗口只包含过去；标准化不能读取未来目标。
        """只用过去窗口计算尺度；连续分块后预测下一个数值片段。"""
        mean = x.mean(-1, keepdim=True)
        scale = x.std(-1, keepdim=True).clamp_min(0.01)
        # 沿时间每四个数分成一个 token，保留批次轴。
        patches = ((x - mean) / scale).unfold(-1, self.patch, self.patch)
        n = patches.size(1)
        h = self.embed(patches) + self.position[:, :n]
        # 上三角屏蔽未来 patch；最后状态直接输出下一片段。
        mask = torch.ones(n, n, dtype=torch.bool, device=x.device).triu(1)
        h = self.decoder(h, mask=mask)
        return self.head(h[:, -1]) * scale + mean


def batch(count, generator):
    """从指定随机源生成历史和未来，避免训练测试共用采样状态。"""
    phase = torch.rand(count, 1, generator=generator) * 2 * math.pi
    freq = 0.12 + torch.rand(count, 1, generator=generator) * 0.14
    amp = 0.5 + torch.rand(count, 1, generator=generator)
    t = torch.arange(36).float()[None]
    s = amp * torch.sin(t * freq + phase)
    return s[:, :32], s[:, 32:]


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    train_rng, test_rng = torch.Generator().manual_seed(
        11
    ), torch.Generator().manual_seed(99)
    model = PatchForecaster()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(100):
        x, y = batch(32, train_rng)
        loss = nn.functional.mse_loss(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        x, y = batch(128, test_rng)
        pred = model(x)
        mae = (pred - y).abs().mean().item()
        baseline = (x[:, -1:] - y).abs().mean().item()
    assert pred.shape == y.shape and torch.isfinite(pred).all()
    assert mae < baseline, (mae, baseline)
    print(
        f"timeseries PASS: held-out synthetic MAE={mae:.4f}; last-value MAE={baseline:.4f}"
    )


if __name__ == "__main__":
    main()
