"""用周期热方程检验谱算子，再比较两组降水预报的均值与超阈概率。"""

import math
import torch
from torch import nn


def heat_operator(field, diffusivity, time):
    # 同一物理区间 [0,2π) 上改变网格；频率用物理单位而非数组编号猜测。
    size = field.size(-1)
    frequency = (
        torch.fft.rfftfreq(size, d=2 * math.pi / size, dtype=field.dtype)
        * 2
        * math.pi
    )
    spectrum = torch.fft.rfft(field, norm="forward")
    multiplier = torch.exp(-diffusivity * frequency.square() * time)
    return torch.fft.irfft(spectrum * multiplier, n=size, norm="forward")


class SpectralMultiplier(nn.Module):
    def __init__(self, modes=8):
        super().__init__()
        self.weights = nn.Parameter(
            torch.randn(modes, dtype=torch.complex128) * 0.1
        )

    def forward(self, field):
        spectrum = torch.fft.rfft(field, norm="forward")
        output = torch.zeros_like(spectrum)
        modes = min(spectrum.size(-1), self.weights.numel())
        output[..., :modes] = spectrum[..., :modes] * self.weights[:modes]
        return torch.fft.irfft(output, n=field.size(-1), norm="forward")


def fit_spectral_step(initial_fields, next_fields, modes):
    """用成对的初始场和下一时刻场，为每个保留的频率拟合复乘子。"""
    inputs = torch.fft.rfft(initial_fields, norm="forward")[..., :modes]
    targets = torch.fft.rfft(next_fields, norm="forward")[..., :modes]
    # 对训练样本求和。某个模式在所有输入中都缺席，就无法从数据确定其系数。
    power = inputs.abs().square().sum(dim=0)
    if torch.any(power < 1e-12):
        raise ValueError("每个待拟合频率都需在训练初值中出现")
    fitted = (inputs.conj() * targets).sum(dim=0) / power
    layer = SpectralMultiplier(modes)
    with torch.no_grad():
        layer.weights.copy_(fitted)
    return layer


def check_learned_rollout():
    """在 32 点已知频带上拟合一步，再换初值和网格检验滚动误差。"""
    train_grid = torch.arange(32, dtype=torch.float64) * (2 * math.pi / 32)
    train = torch.stack([
        1 + train_grid.sin() + (2 * train_grid).cos(),
        (train_grid + 0.3).sin() - (3 * train_grid).sin(),
    ])
    # 解析解只用来制作配对标签，拟合函数接触不到扩散系数。
    next_fields = heat_operator(train, diffusivity=0.2, time=0.4)
    layer = fit_spectral_step(train, next_fields, modes=4)

    test_grid = torch.arange(64, dtype=torch.float64) * (2 * math.pi / 64)
    test = 0.3 + (test_grid - 0.7).cos() + 0.6 * (3 * test_grid).cos()
    with torch.no_grad():
        prediction = test.clone()
        for _ in range(5):
            prediction = layer(prediction)
        expected = heat_operator(test, diffusivity=0.2, time=2.0)
        torch.testing.assert_close(prediction, expected, atol=1e-10, rtol=1e-10)
        # 加入训练频带之外的第 5 个模式。截断层会舍去它，解析解仍有剩余振幅。
        high = (5 * test_grid).sin()
        exact = heat_operator(high, diffusivity=0.2, time=0.4)
        prediction = layer(high)
        rmse = (prediction - exact).square().mean().sqrt()
        assert math.isclose(rmse.item(), math.exp(-2) / math.sqrt(2), abs_tol=1e-10)
    return rmse.item()


def score_rain_event(members, observed, threshold):
    """每行是一次预报，每列是一个等权成员。分别给均值和事件概率评分。"""
    mean_error = (members.mean(dim=1) - observed).abs().mean()
    probability = (members > threshold).to(members.dtype).mean(dim=1)
    occurred = (observed > threshold).to(members.dtype)
    brier = (probability - occurred).square().mean()
    return mean_error, brier


def main():
    torch.manual_seed(7)
    for size in (32, 64):
        grid = torch.arange(size, dtype=torch.float64) * 2 * math.pi / size
        field = torch.sin(3 * grid) + 0.25 * torch.cos(5 * grid)
        expected = math.exp(-0.2 * 9 * 0.4) * torch.sin(
            3 * grid
        ) + 0.25 * math.exp(-0.2 * 25 * 0.4) * torch.cos(5 * grid)
        actual = heat_operator(field, torch.tensor(0.2, dtype=field.dtype), 0.4)
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-7)
    parameter = nn.Parameter(torch.tensor(0.15, dtype=torch.float64))
    loss = (heat_operator(field, parameter, 0.4) - expected).square().mean()
    loss.backward()
    assert parameter.grad.abs() > 0
    layer = SpectralMultiplier()
    (layer(field) - expected).square().mean().backward()
    assert layer.weights.grad.abs().sum() > 0
    assert layer(torch.zeros(32, dtype=torch.float64)).shape == (32,)
    unseen_rmse = check_learned_rollout()

    # 两天观测在同一个站点，预报的累计时段和观测一致，成员数都为 2。
    observed = torch.tensor([0.0, 20.0])
    wide = torch.tensor([[0.0, 20.0], [0.0, 20.0]])
    narrow = torch.full_like(wide, 10.0)
    wide_mae, wide_brier = score_rain_event(wide, observed, threshold=15)
    narrow_mae, narrow_brier = score_rain_event(narrow, observed, threshold=15)
    assert wide_mae.item() == narrow_mae.item() == 10
    assert (wide_brier.item(), narrow_brier.item()) == (0.25, 0.5)
    print(
        f"scientific_fields PASS: five learned steps on a new grid; "
        f"unseen-mode RMSE={unseen_rmse:.4f}; mean MAE=10 mm; "
        f"Brier scores={wide_brier:.2f}, {narrow_brier:.2f}"
    )


if __name__ == "__main__":
    main()
