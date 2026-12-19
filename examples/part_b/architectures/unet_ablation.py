"""TinyUNet 干预实验：分别移去跳连或深层支路，比较边界与内部像素的错误率。

教学设定：16×16 合成图，前景为两个随机矩形，输入 = 掩码 + N(0, 0.8²) 噪声；
边界像素指 3×3 邻域内同时含前景与背景的像素。只说明本合成任务上的相对差异。
"""

import torch
from torch.nn import functional as F

from unet import TinyUNet


class Ablated(TinyUNet):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode  # "full" | "no_skip" | "no_deep"

    def forward(self, x):
        skip = self.local(x)
        low = self.coarse(F.avg_pool2d(skip, 2))
        up = F.interpolate(
            low, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        if self.mode == "no_skip":  # 只移去跳连送入融合层的那份 skip
            skip = torch.zeros_like(skip)
        if self.mode == "no_deep":  # 只移去深层支路的上采样结果
            up = torch.zeros_like(up)
        return self.fuse(torch.cat([skip, up], dim=1))


def make_batch(generator, n=64, size=16, sigma=0.8):
    mask = torch.zeros(n, 1, size, size)
    for i in range(n):
        for _ in range(2):
            r, c = torch.randint(0, size - 3, (2,), generator=generator).tolist()
            h, w = torch.randint(3, 9, (2,), generator=generator).tolist()
            mask[i, 0, r : r + h, c : c + w] = 1
    return mask + sigma * torch.randn(mask.shape, generator=generator), mask


def boundary(mask):
    high = F.max_pool2d(mask, 3, 1, 1)
    low = -F.max_pool2d(-mask, 3, 1, 1)
    return high != low


def predict_test_set(mode, seed, steps=600):
    """让汇总统计和逐像素对照图共用训练过程与同一批测试输入。"""
    torch.manual_seed(seed)
    model = Ablated(mode)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    generator = torch.Generator().manual_seed(100 + seed)
    for _ in range(steps):
        x, mask = make_batch(generator)
        loss = F.binary_cross_entropy_with_logits(model(x), mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x, mask = make_batch(torch.Generator().manual_seed(999), n=512)
    with torch.no_grad():
        prediction = (model(x) > 0).float()
    return x, mask, prediction


def run(mode, seed, steps=600):
    _, mask, prediction = predict_test_set(mode, seed, steps)
    wrong = prediction != mask
    edge = boundary(mask)
    return wrong[edge].float().mean().item(), wrong[~edge].float().mean().item()


def main():
    torch.set_num_threads(2)
    result = {}
    for mode in ("full", "no_skip", "no_deep"):
        per_seed = [run(mode, seed) for seed in (0, 1)]
        for seed, (b, i) in zip((0, 1), per_seed):
            print(f"  {mode:8s} seed={seed} boundary_err={b:.4f} interior_err={i:.4f}")
        errors = torch.tensor(per_seed).mean(0)
        result[mode] = errors
        print(f"{mode:8s} boundary_err={errors[0]:.4f} interior_err={errors[1]:.4f}")
    assert result["full"][0] < result["no_skip"][0]  # 跳连降低边界错误
    assert result["full"][1] < result["no_deep"][1]  # 深层支路降低内部错误
    # 完整网络并非处处最好：本设定下去掉跳连后内部错误反而更低。
    assert result["no_skip"][1] < result["full"][1]
    print("unet ablation PASS: skip helps boundaries, deep path helps interiors")


if __name__ == "__main__":
    main()
