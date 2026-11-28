"""Real CLIP architecture and a minimal type-routed block; random weights."""
import torch
from torch import nn
from transformers import CLIPConfig, CLIPModel


class TypeRoutedBlock(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, width)) for _ in range(2)])

    def forward(self, x, types):
        h, _ = self.attention(x, x, x, need_weights=False)
        h = x + h
        out = h.clone()
        for kind, expert in enumerate(self.experts):
            mask = types == kind
            out[mask] = out[mask] + expert(h[mask])
        return out


def main():
    torch.manual_seed(7)
    model = CLIPModel(CLIPConfig(projection_dim=16,
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=16,
            bos_token_id=1, eos_token_id=2, pad_token_id=0),
        vision_config=dict(image_size=32, patch_size=8, hidden_size=32,
            intermediate_size=64, num_hidden_layers=2, num_attention_heads=4))).eval()
    ids = torch.tensor([[1, 4, 5, 2], [1, 8, 9, 2]])
    pixels = torch.randn(2, 3, 32, 32)
    out = model(input_ids=ids, pixel_values=pixels, return_loss=True)
    torch.testing.assert_close(out.logits_per_image, out.logits_per_text.T)
    out.loss.backward()
    assert model.visual_projection.weight.grad.abs().sum() > 0
    with torch.no_grad():
        changed = model(input_ids=ids.flip(0), pixel_values=pixels)
        torch.testing.assert_close(out.image_embeds, changed.image_embeds)
    routed = TypeRoutedBlock()
    x = torch.randn(2, 6, 32)
    types = torch.tensor([[0, 0, 0, 1, 1, 1]]).expand(2, -1)
    result = routed(x, types)
    result.square().mean().backward()
    assert all(e[0].weight.grad.abs().sum() > 0 for e in routed.experts)
    print("multimodal PASS: contrastive loss; independent CLIP encoders; gradients in both type-routed experts")


if __name__ == '__main__':
    main()
