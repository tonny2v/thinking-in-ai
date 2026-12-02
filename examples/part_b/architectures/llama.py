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
    # 初始化时 RMSNorm 权重全为 1，先扰动，乘权重这一步才真正被检验
    with torch.no_grad():
        layer.input_layernorm.weight.uniform_(0.5, 1.5)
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
    # 位置 t 的 logits 预测 ids[t+1]：手工错位后应与库内损失一致
    logits = model(ids, use_cache=False).logits
    shifted = nn.functional.cross_entropy(logits[0, :-1], ids[0, 1:])
    torch.testing.assert_close(loss, shifted)
    loss.backward()
    assert model.model.embed_tokens.weight.grad.abs().sum() > 0
    # GQA：缓存只存 2 个 K/V 头；长度 32、float32 时两层共 8192 字节
    cache_ids = torch.randint(0, 32, (1, 32))
    with torch.no_grad():
        cache = model(cache_ids, use_cache=True).past_key_values
    head_dim = config.hidden_size // config.num_attention_heads
    assert cache.layers[0].keys.shape == (1, config.num_key_value_heads, 32, head_dim)
    kv_bytes = sum(
        (c.keys.numel() + c.values.numel()) * c.keys.element_size()
        for c in cache.layers
    )
    assert kv_bytes == 2 * 1 * 32 * 2 * 8 * 2 * 4 == 8192
    print(
        "llama PASS: real tiny Llama, RMSNorm, SwiGLU, shifted causal loss, GQA cache 8192 B"
    )


if __name__ == "__main__":
    main()
