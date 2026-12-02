"""随机 ViT、简化提示掩码与时间条件 latent Transformer；不代表实际视觉能力。"""

import torch
from torch import nn
from transformers import ViTConfig, ViTModel


class TinyFlowTransformer(nn.Module):
    """Minimal time-conditioned latent transformer; not a pretrained DiT."""

    def __init__(self):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.patch = nn.Conv2d(4, 32, kernel_size=2, stride=2)
        self.position = nn.Parameter(torch.randn(1, 16, 32) * 0.02)
        self.time = nn.Sequential(
            nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 32)
        )
        layer = nn.TransformerEncoderLayer(
            32, 4, 64, dropout=0.0, batch_first=True
        )
        self.blocks = nn.TransformerEncoder(
            layer, 2, enable_nested_tensor=False
        )
        self.out = nn.Linear(32, 16)  # 4 channels x 2x2 latent patch

    def forward(self, latent, time):
        """输入 [批次, 4, 8, 8] latent 和每条样本的时间，输出同形速度。"""
        tokens = self.patch(latent).flatten(2).transpose(1, 2)
        tokens = tokens + self.position + self.time(time[:, None])[:, None]
        # 线性层把每个 token 映成 4 通道 × 2 × 2 的速度块，再拼回 8 × 8 网格。
        patches = self.out(self.blocks(tokens))
        return (
            patches.reshape(-1, 4, 4, 4, 2, 2)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(-1, 4, 8, 8)
        )


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    image = torch.randn(2, 3, 32, 32)
    patch = nn.Conv2d(3, 32, kernel_size=8, stride=8)
    patches = nn.functional.unfold(image, 8, stride=8).transpose(1, 2)
    linear = nn.functional.linear(patches, patch.weight.flatten(1), patch.bias)
    torch.testing.assert_close(linear, patch(image).flatten(2).transpose(1, 2))
    model = ViTModel(
        ViTConfig(
            image_size=32,
            patch_size=8,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
        )
    )
    # 主干冻结，但提示头仍可学习。
    model.requires_grad_(False).eval()
    # 不用 no_grad：主干是否冻结只由 requires_grad 决定，下面“主干无梯度”的断言才有意义。
    tokens = model(pixel_values=image).last_hidden_state
    assert tokens.shape == (2, 17, 32)  # CLS + 4x4 patches
    # A coordinate prompt reads image tokens and becomes a mask query.
    prompt = nn.Linear(2, 32)
    attention = nn.MultiheadAttention(32, 4, batch_first=True)
    # 一个坐标提示读取图像 token，形成低分辨率掩码。
    query = prompt(torch.tensor([[[0.2, 0.4]], [[0.8, 0.6]]]))
    query, _ = attention(query, tokens[:, 1:], tokens[:, 1:])
    logits = (query @ tokens[:, 1:].transpose(1, 2)).reshape(2, 1, 4, 4)
    logits = nn.functional.interpolate(
        logits, (32, 32), mode="bilinear", align_corners=False
    )
    target = torch.zeros_like(logits)
    target[:, :, 8:24, 8:24] = 1
    nn.functional.binary_cross_entropy_with_logits(logits, target).backward()
    assert prompt.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())
    # 这是独立的流匹配梯度实验，不是已训练的图像生成器。
    flow = TinyFlowTransformer()
    clean, noise = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8)
    time = torch.rand(2)
    noisy = (1 - time[:, None, None, None]) * clean + time[
        :, None, None, None
    ] * noise
    velocity = flow(noisy, time)
    nn.functional.mse_loss(velocity, noise - clean).backward()
    assert flow.time[0].weight.grad.abs().sum() > 0
    # For this straight path an oracle velocity recovers clean data at t=0.
    reconstructed = noise.clone()
    for _ in range(8):
        reconstructed -= (noise - clean) / 8
    torch.testing.assert_close(reconstructed, clean, atol=1e-6, rtol=1e-5)
    print(
        "vision PASS: patch projection; ViT tokens; frozen backbone; prompt and flow gradients; reverse integration"
    )


if __name__ == "__main__":
    main()
