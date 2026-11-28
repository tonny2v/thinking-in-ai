"""ViT token tracing and a simplified prompt-to-mask decoder; random weights."""
import torch
from torch import nn
from transformers import ViTConfig, ViTModel


class TinyFlowTransformer(nn.Module):
    """Minimal time-conditioned latent transformer; not a pretrained DiT."""
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(4, 32, kernel_size=2, stride=2)
        self.position = nn.Parameter(torch.randn(1, 16, 32) * .02)
        self.time = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 32))
        layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0., batch_first=True)
        self.blocks = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Linear(32, 16)  # 4 channels x 2x2 latent patch

    def forward(self, latent, time):
        tokens = self.patch(latent).flatten(2).transpose(1, 2)
        tokens = tokens + self.position + self.time(time[:, None])[:, None]
        patches = self.out(self.blocks(tokens))
        return patches.reshape(-1, 4, 4, 4, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(-1, 4, 8, 8)


def main():
    torch.manual_seed(7)
    image = torch.randn(2, 3, 32, 32)
    patch = nn.Conv2d(3, 32, kernel_size=8, stride=8)
    patches = nn.functional.unfold(image, 8, stride=8).transpose(1, 2)
    linear = nn.functional.linear(patches, patch.weight.flatten(1), patch.bias)
    torch.testing.assert_close(linear, patch(image).flatten(2).transpose(1, 2))
    model = ViTModel(ViTConfig(image_size=32, patch_size=8, hidden_size=32,
        num_hidden_layers=2, num_attention_heads=4, intermediate_size=64))
    model.requires_grad_(False).eval()
    with torch.no_grad():
        tokens = model(pixel_values=image).last_hidden_state
    assert tokens.shape == (2, 17, 32)  # CLS + 4x4 patches
    # A coordinate prompt reads image tokens and becomes a mask query.
    prompt = nn.Linear(2, 32)
    attention = nn.MultiheadAttention(32, 4, batch_first=True)
    query = prompt(torch.tensor([[[.2, .4]], [[.8, .6]]]))
    query, _ = attention(query, tokens[:, 1:], tokens[:, 1:])
    logits = (query @ tokens[:, 1:].transpose(1, 2)).reshape(2, 1, 4, 4)
    logits = nn.functional.interpolate(logits, (32, 32), mode='bilinear', align_corners=False)
    target = torch.zeros_like(logits); target[:, :, 8:24, 8:24] = 1
    nn.functional.binary_cross_entropy_with_logits(logits, target).backward()
    assert prompt.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())
    flow = TinyFlowTransformer()
    clean, noise = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8)
    time = torch.rand(2)
    noisy = (1-time[:, None, None, None]) * clean + time[:, None, None, None] * noise
    velocity = flow(noisy, time)
    nn.functional.mse_loss(velocity, noise-clean).backward()
    assert flow.time[0].weight.grad.abs().sum() > 0
    # For this straight path an oracle velocity recovers clean data at t=0.
    reconstructed = noise.clone()
    for _ in range(8):
        reconstructed -= (noise-clean) / 8
    torch.testing.assert_close(reconstructed, clean, atol=1e-6, rtol=1e-5)
    print("vision PASS: patch projection; ViT tokens; frozen backbone; prompt and flow gradients; reverse integration")


if __name__ == '__main__':
    main()
