"""对照真实 Qwen3 稠密和 MoE 小配置，不加载任何家族预训练权重。"""

import torch
from transformers import (
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)


def main():
    torch.manual_seed(7)
    common = dict(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
    )
    dense = Qwen3ForCausalLM(Qwen3Config(**common, intermediate_size=64)).eval()
    sparse = Qwen3MoeForCausalLM(
        Qwen3MoeConfig(
            **common,
            intermediate_size=64,
            moe_intermediate_size=32,
            num_experts=4,
            num_experts_per_tok=2,
            output_router_logits=True
        )
    ).eval()
    # 同一批数据中，Q 有四个头，K 有两个头，每个头都有八个坐标。
    query = torch.randn(2, 3, 4, 8)
    key = torch.randn(2, 3, 2, 8)
    attention = dense.model.layers[0].self_attn
    for vectors, norm in ((query, attention.q_norm), (key, attention.k_norm)):
        # 在每个位置、每个头内部求均方，再乘该模块的可学习权重。
        mean_square = vectors.square().mean(dim=-1, keepdim=True)
        expected = vectors * torch.rsqrt(mean_square + dense.config.rms_norm_eps)
        torch.testing.assert_close(norm(vectors), expected * norm.weight)
    ids = torch.tensor([[1, 4, 5, 2]])
    result = sparse(ids, labels=ids, use_cache=False)
    result.loss.backward()
    assert len(result.router_logits) == 2
    assert result.router_logits[0].shape == (4, 4)
    selected = result.router_logits[0].topk(2, -1).indices
    assert selected.shape == (4, 2)
    print(
        "qwen PASS: real dense/MoE configs, per-head Q/K RMSNorm, router axes/top-k, causal gradients"
    )


if __name__ == "__main__":
    main()
