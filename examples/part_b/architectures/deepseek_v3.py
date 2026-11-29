"""用小张量核对 MLA 的投影吸收和 V3 路由的选取、加权步骤。"""

import math

import torch


def causal_weights(content_score, q_rope, k_rope, content_dim):
    # 旋转位置分量预先给定，标尺仍按原始查询头的宽度计算。
    position_score = torch.einsum("bhtr,bsr->bhts", q_rope, k_rope)
    scale = math.sqrt(content_dim + q_rope.size(-1))
    scores = (content_score + position_score) / scale
    future = torch.ones(scores.shape[-2:], dtype=torch.bool).triu(1)
    return scores.masked_fill(future, -torch.inf).softmax(-1)


def expanded_attention(c, q, k_up, v_up, q_rope, k_rope):
    # 先展开历史的逐头内容 K/V，再与查询匹配。
    keys = torch.einsum("bsr,hrd->bhsd", c, k_up)
    values = torch.einsum("bsr,hrv->bhsv", c, v_up)
    scores = torch.einsum("bhtd,bhsd->bhts", q, keys)
    weights = causal_weights(scores, q_rope, k_rope, q.size(-1))
    return torch.einsum("bhts,bhsv->bhtv", weights, values)


def absorbed_attention(c, q, k_up, v_up, q_rope, k_rope):
    # 把内容键的升维移到查询侧；共享历史只留下 c 和位置键。
    latent_query = torch.einsum("bhtd,hrd->bhtr", q, k_up)
    scores = torch.einsum("bhtr,bsr->bhts", latent_query, c)
    weights = causal_weights(scores, q_rope, k_rope, q.size(-1))
    summary = torch.einsum("bhts,bsr->bhtr", weights, c)
    return torch.einsum("bhtr,hrv->bhtv", summary, v_up)


def route(logits, bias, num_groups, group_limit, top_k, scale):
    # 有偏置的分数用于选组、选专家；返回权重取自未加偏置的分数。
    affinity = logits.sigmoid()
    adjusted = (affinity + bias).unflatten(-1, (num_groups, -1))
    group_score = adjusted.topk(2, dim=-1).values.sum(-1)
    chosen_groups = group_score.topk(group_limit, dim=-1).indices
    allowed = torch.zeros_like(group_score, dtype=torch.bool)
    allowed.scatter_(-1, chosen_groups, True)
    selected = (
        adjusted.masked_fill(~allowed.unsqueeze(-1), -torch.inf)
        .flatten(-2)
        .topk(top_k, dim=-1)
        .indices
    )
    weights = affinity.gather(-1, selected)
    return selected, scale * weights / weights.sum(-1, keepdim=True)


def main():
    torch.manual_seed(7)
    # c 是归一化后的共享状态；q_rope、k_rope 表示已经旋转的分量。
    c = torch.randn(1, 6, 3, dtype=torch.float64, requires_grad=True)
    q = torch.randn(1, 4, 6, 4, dtype=c.dtype)
    k_up = torch.randn(4, 3, 4, dtype=c.dtype)
    v_up = torch.randn(4, 3, 4, dtype=c.dtype)
    q_rope = torch.randn(1, 4, 6, 2, dtype=c.dtype)
    k_rope = torch.randn(1, 6, 2, dtype=c.dtype)
    expanded = expanded_attention(c, q, k_up, v_up, q_rope, k_rope)
    absorbed = absorbed_attention(c, q, k_up, v_up, q_rope, k_rope)
    torch.testing.assert_close(expanded, absorbed)
    grad_a = torch.autograd.grad(expanded.square().mean(), c)[0]
    grad_b = torch.autograd.grad(absorbed.square().mean(), c)[0]
    torch.testing.assert_close(grad_a, grad_b)

    # 两组各两个专家。给第二组加选择偏置，改变选中的组。
    logits = torch.tensor([[1.2, 0.8, 0.3, -0.2]])
    bias = torch.tensor([0.0, 0.0, 0.5, 0.5])
    old, _ = route(logits, torch.zeros_like(bias), 2, 1, 2, 2.5)
    selected, weights = route(logits, bias, 2, 1, 2, 2.5)
    assert old.tolist() == [[0, 1]]
    assert selected.tolist() == [[2, 3]]
    raw = logits.sigmoid()[0, 2:]
    torch.testing.assert_close(weights[0], 2.5 * raw / raw.sum())

    # 原始 V3 671B 的配置下，算每 token、每层的逻辑缓存元素数。
    expanded_size = 128 * (128 + 64 + 128)
    absorbed_size = 512 + 64
    print(
        f"deepseek_v3 PASS: MLA cache {expanded_size}->{absorbed_size} elements; group routing"
    )


if __name__ == "__main__":
    main()
