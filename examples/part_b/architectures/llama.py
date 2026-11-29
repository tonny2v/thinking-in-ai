"""调用真实 Transformers Llama 小配置，逐式核对 RMSNorm 与 SwiGLU。"""

import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM


def main():
    torch.manual_seed(7)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(config).eval()
    layer = model.model.layers[0]
    x = torch.randn(2, 4, 32)
    normalized = x * torch.rsqrt(
        x.square().mean(-1, keepdim=True) + config.rms_norm_eps
    )
    torch.testing.assert_close(
        layer.input_layernorm(x), normalized * layer.input_layernorm.weight
    )
    mlp = layer.mlp
    manual = mlp.down_proj(
        nn.functional.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
    )
    torch.testing.assert_close(mlp(x), manual)
    ids = torch.tensor([[1, 4, 5, 2]])
    loss = model(ids, labels=ids, use_cache=False).loss
    loss.backward()
    assert model.model.embed_tokens.weight.grad.abs().sum() > 0
    print(
        "llama PASS: real tiny Llama, RMSNorm, SwiGLU, internally shifted causal loss"
    )


if __name__ == "__main__":
    main()
