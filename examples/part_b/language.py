"""Real Transformers Qwen3 implementation, tiny random config; no downloads."""
import torch
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM


class TopKExperts(nn.Module):
    """Small separate routing demo; not Qwen3's production MoE implementation."""
    def __init__(self, width=16, experts=4, top_k=2):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(width, experts)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(width, 32), nn.SiLU(),
                                                  nn.Linear(32, width)) for _ in range(experts)])

    def forward(self, x):
        logits, indices = self.router(x).topk(self.top_k, dim=-1)
        gates = logits.softmax(-1)
        output = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            token, slot = (indices == i).nonzero(as_tuple=True)
            if token.numel():
                output.index_add_(0, token, expert(x[token]) * gates[token, slot, None])
        return output


def main():
    torch.manual_seed(7)
    config = Qwen3Config(vocab_size=64, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=128, attention_dropout=0.,
        pad_token_id=0, bos_token_id=1, eos_token_id=2)
    config._attn_implementation = 'eager'
    model = Qwen3ForCausalLM(config).eval()
    ids = torch.tensor([[1, 5, 8, 9, 12, 2]])
    with torch.no_grad():
        full = model(ids, use_cache=False).logits
        changed = ids.clone(); changed[:, 3:] = 20
        torch.testing.assert_close(full[:, :3], model(changed).logits[:, :3])
        cache = None; pieces = []
        for t in range(ids.size(1)):
            out = model(ids[:, t:t+1], past_key_values=cache, use_cache=True)
            pieces.append(out.logits); cache = out.past_key_values
        torch.testing.assert_close(full, torch.cat(pieces, 1), atol=1e-5, rtol=1e-4)
    loss = model(ids, labels=ids, use_cache=False).loss  # model shifts labels internally
    loss.backward()
    assert torch.isfinite(loss) and model.model.embed_tokens.weight.grad.abs().sum() > 0
    moe = TopKExperts()
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.bias.copy_(torch.tensor([4., 3., -3., -4.]))
    moe(torch.randn(5, 16)).square().mean().backward()
    assert moe.experts[0][0].weight.grad.abs().sum() > 0
    assert moe.experts[2][0].weight.grad is None
    assert moe.router.weight.grad.abs().sum() > 0
    print(f"language PASS: causality; KV-cache; shifted-label loss={loss.item():.4f}; sparse expert gradients")


if __name__ == '__main__':
    main()
