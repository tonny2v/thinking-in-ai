"""周期热方程的谱解与可学习频域映射；不是完整 FNO 或天气模型。"""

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
    print(
        "scientific_fields PASS: spectral solution on two grids; physical-parameter and learned-multiplier gradients (not full neural-operator validation)"
    )


if __name__ == "__main__":
    main()
