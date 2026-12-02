"""在一个 CPU 进程里模拟多个 rank，核对序列并行、上下文并行与专家并行的张量等式。

每个“rank”只是列表里的一份张量，集合通信用 cat、sum、split 在本地模拟。
这里验证的是分片后的计算与整段计算相等，不测量真实通信、显存或吞吐。
"""

import math

import torch
import torch.nn.functional as F

torch.set_num_threads(1)
DTYPE = torch.float64


def all_gather(shards, dim):
    # 每个 rank 拿到全部分片按 rank 顺序拼接的结果。
    full = torch.cat(shards, dim=dim)
    return [full.clone() for _ in shards]


def reduce_scatter(partials, dim):
    # 先逐元素求和，再沿 dim 切成等份，第 r 份留在 rank r。
    return list(torch.stack(partials).sum(0).chunk(len(partials), dim=dim))


def all_to_all(shards, scatter_dim, gather_dim):
    # rank i 把自己的张量沿 scatter_dim 切成 P 份，第 j 份发给 rank j；
    # rank j 把收到的 P 份按来源 rank 顺序沿 gather_dim 拼接。
    world = len(shards)
    pieces = [s.chunk(world, dim=scatter_dim) for s in shards]
    return [torch.cat([pieces[i][j] for i in range(world)], dim=gather_dim) for j in range(world)]


def sequence_parallel_mlp(x, ln_weight, up, down, t):
    # x: [序列, 隐藏]。LayerNorm 和 Dropout 区按序列切成 t 段，矩阵乘法区按隐藏维切。
    x_shards = list(x.chunk(t, dim=0))
    y_shards = [F.layer_norm(xs, xs.shape[-1:], ln_weight) for xs in x_shards]
    # 入口 g：前向 all-gather，把序列收齐后才能乘列切的升维权重。
    y_full = all_gather(y_shards, dim=0)
    up_cols, down_rows = up.chunk(t, dim=1), down.chunk(t, dim=0)
    partials = [F.gelu(y_full[r] @ up_cols[r]) @ down_rows[r] for r in range(t)]
    # 出口 g-bar：前向 reduce-scatter，求和与按序列重新切分一步完成。
    return reduce_scatter(partials, dim=0), partials


def ring_attention(q, k, v, world, causal):
    # q, k, v: [序列, 头维]。rank r 固定持有第 r 段 Q，KV 段每步沿环传给下一个 rank。
    s, d = q.shape
    block = s // world
    q_blocks, kv = list(q.split(block)), list(zip(k.split(block), v.split(block)))
    # 每个 rank 维护行最大值 m、指数和 denom、未归一化输出 acc，即 online softmax 的三项状态。
    m = [torch.full((block, 1), -math.inf, dtype=q.dtype) for _ in range(world)]
    denom = [torch.zeros(block, 1, dtype=q.dtype) for _ in range(world)]
    acc = [torch.zeros(block, d, dtype=q.dtype) for _ in range(world)]
    owner = list(range(world))  # owner[r]：此刻 rank r 手里的 KV 段来自哪个 rank
    computed_blocks = 0
    for step in range(world):
        for r in range(world):
            src = owner[r]
            if causal and src > r:
                continue  # 整段 KV 都在未来位置，因果掩码下这一块全被遮住
            k_blk, v_blk = kv[r]  # rank r 此刻手里的那一段
            scores = q_blocks[r] @ k_blk.T / math.sqrt(d)
            if causal and src == r:
                scores = scores.masked_fill(torch.ones(block, block).triu(1).bool(), -math.inf)
            m_new = torch.maximum(m[r], scores.amax(-1, keepdim=True))
            p = torch.exp(scores - m_new)
            scale = torch.exp(m[r] - m_new)  # 旧状态按新最大值重标定
            denom[r] = denom[r] * scale + p.sum(-1, keepdim=True)
            acc[r] = acc[r] * scale + p @ v_blk
            m[r] = m_new
            computed_blocks += 1
        if step == world - 1:
            break  # P 步计算只需 P-1 次传递
        # 环上一步：每个 rank 把 KV 段发给 r+1，同时从 r-1 收到新段。
        kv = [kv[(r - 1) % world] for r in range(world)]
        owner = [owner[(r - 1) % world] for r in range(world)]
    out = torch.cat([acc[r] / denom[r] for r in range(world)])
    return out, computed_blocks


def causal_work(world, chunks_of_rank):
    # 统计因果掩码下每个 rank 的 Q 要与多少个 KV 位置相乘（只数可见的 (q, k) 对）。
    work = []
    for r in range(world):
        positions = torch.cat([chunk for chunk in chunks_of_rank(r)])
        work.append(int((positions + 1).sum()))  # 位置 i 看得见 0..i，共 i+1 个键
    return work


def zigzag_balance(seq_len, world):
    # 连续切：rank r 拿第 r 段。之字形切：先切 2P 段，rank r 拿第 r 段和第 2P-1-r 段。
    pos = torch.arange(seq_len)
    contiguous = pos.chunk(world)
    halves = pos.chunk(2 * world)
    contiguous_work = causal_work(world, lambda r: [contiguous[r]])
    zigzag_work = causal_work(world, lambda r: [halves[r], halves[2 * world - 1 - r]])
    return contiguous_work, zigzag_work


def ulysses_attention(q, k, v, world, causal):
    # q, k, v: [序列, 头数, 头维]，进入时每个 rank 只持有 1/P 段序列、全部头。
    heads = q.shape[1]
    assert heads % world == 0, "等分路径要求头数能被并行度整除"
    q_s, k_s, v_s = (list(t.chunk(world, dim=0)) for t in (q, k, v))
    # 第一次 all-to-all：沿头维切出去、沿序列维收回来 → 每个 rank 持有完整序列、H/P 个头。
    q_h, k_h, v_h = (all_to_all(t, scatter_dim=1, gather_dim=0) for t in (q_s, k_s, v_s))
    out_h = [
        F.scaled_dot_product_attention(
            qh.transpose(0, 1), kh.transpose(0, 1), vh.transpose(0, 1), is_causal=causal
        ).transpose(0, 1)
        for qh, kh, vh in zip(q_h, k_h, v_h)
    ]
    # 第二次 all-to-all 反过来：沿序列切、沿头维收，回到按序列分片的布局。
    out_s = all_to_all(out_h, scatter_dim=0, gather_dim=1)
    return torch.cat(out_s, dim=0), q_h[0].shape


def capacity_routing(expert_choice, gates, num_experts, capacity):
    # GShard 算法 1 的确定性版本：先给所有 token 分配第一选择，再分配第二选择；
    # 每个专家按到达顺序计数，计数达到容量后的分配被丢弃（不做随机路由）。
    tokens, top_k = expert_choice.shape
    keep = torch.zeros(tokens, top_k, dtype=torch.bool)
    slot = torch.full((tokens, top_k), -1)
    count = [0] * num_experts
    for choice in range(top_k):
        for s in range(tokens):
            e = int(expert_choice[s, choice])
            if count[e] < capacity:
                keep[s, choice], slot[s, choice] = True, count[e]
            count[e] += 1
    combine = gates * keep
    return keep, slot, combine, count


def expert_parallel_moe(x_shards, gates_shards, choice_shards, experts, capacity_factor):
    # x_shards[r]：rank r 本地的 token；专家 e 放在 rank e // (E/ep)。
    ep, num_experts = len(x_shards), len(experts)
    local_experts = num_experts // ep
    tokens, top_k = choice_shards[0].shape
    # 每个 rank 只按本地 token 数定容量，对应 GShard 的局部分组和 Megatron 的 get_capacity。
    capacity = math.ceil(tokens * top_k / num_experts * capacity_factor)
    send, routes = [], []
    for x, gates, choice in zip(x_shards, gates_shards, choice_shards):
        keep, slot, combine, _ = capacity_routing(choice, gates, num_experts, capacity)
        # 1) 本地 token 写进 [专家, 容量, 隐藏] 的发送缓冲，空槽保持 0（静态形状）。
        buf = torch.zeros(num_experts, capacity, x.shape[1], dtype=x.dtype)
        for s, c in keep.nonzero().tolist():
            buf[choice[s, c], slot[s, c]] = x[s]
        send.append(buf)
        routes.append((keep, slot, combine))
    # 2) dispatch all-to-all：沿专家维切出去，沿槽位维收回来 → [本地专家, ep×容量, 隐藏]。
    recv = all_to_all(send, scatter_dim=0, gather_dim=1)
    # 3) 各 rank 只算自己持有的专家，空槽也照算（这是容量因子带来的浪费）。
    processed = [
        torch.stack([experts[r * local_experts + i](recv[r][i]) for i in range(local_experts)])
        for r in range(ep)
    ]
    # 4) combine all-to-all 是 dispatch 的逆：沿槽位维切回去，沿专家维收回来。
    back = all_to_all(processed, scatter_dim=1, gather_dim=0)
    # 5) 每个 token 取回自己的槽位，乘门值后相加；被丢弃的分配贡献 0，只剩残差。
    outs = []
    for r, (keep, slot, combine) in enumerate(routes):
        out = torch.zeros_like(x_shards[r])
        for s, c in keep.nonzero().tolist():
            out[s] += combine[s, c] * back[r][choice_shards[r][s, c], slot[s, c]]
        outs.append(out)
    keeps = torch.cat([route[0] for route in routes])
    return outs, keeps, capacity


def switch_aux_loss(router_probs, expert_choice, num_experts):
    # Switch 式 (4)–(6)：N · Σ f_i · P_i，f 是 top-1 分到各专家的比例，P 是平均路由概率。
    f = torch.bincount(expert_choice[:, 0], minlength=num_experts).to(router_probs.dtype)
    f = f / expert_choice.shape[0]
    p = router_probs.mean(0)
    return num_experts * (f * p).sum()


def rank_groups(sizes, axis):
    # sizes 按 Megatron 的编号顺序给出（变化最快的维在前），rank = Σ 下标 × 步长。
    names = list(sizes)
    strides, acc = {}, 1
    for n in names:
        strides[n], acc = acc, acc * sizes[n]
    groups = {}
    for rank in range(acc):
        idx = {n: (rank // strides[n]) % sizes[n] for n in names}
        key = tuple(idx[n] for n in names if n not in axis)
        groups.setdefault(key, []).append(rank)
    return sorted(groups.values())


def main() -> None:
    torch.manual_seed(0)

    # 1. 序列并行：LayerNorm 按序列切、all-gather、列切/行切 MLP、reduce-scatter。
    t, s, h = 2, 6, 4
    x = torch.randn(s, h, dtype=DTYPE)
    ln_weight = torch.rand(h, dtype=DTYPE) + 0.5
    up, down = torch.randn(h, 4 * h, dtype=DTYPE), torch.randn(4 * h, h, dtype=DTYPE)
    sp_out, partials = sequence_parallel_mlp(x, ln_weight, up, down, t)
    reference = F.gelu(F.layer_norm(x, (h,), ln_weight) @ up) @ down
    torch.testing.assert_close(torch.cat(sp_out), reference)
    # reduce-scatter 后再 all-gather，与一次 all-reduce（求和后每卡一份完整结果）相同。
    torch.testing.assert_close(all_gather(sp_out, dim=0)[1], sum(partials))
    # Korthikanti 等式 (2) 与式 (4)，代入其表 3 的 175B 配置（s=2048, h=12288, a=96, t=8, b=1）。
    S, H, A, T = 2048, 12288, 96, 8
    tp_only = S * H * (10 + 24 / T + 5 * A * S / (H * T))
    tp_sp = S * H / T * (34 + 5 * A * S / H)
    assert (tp_only / 2**20, tp_sp / 2**20) == (552.0, 342.0)
    # 表 2 最后几行：再加选择性重算只存 34sbh/t；整层重算只存 2sbh（不随 t 缩小）。
    assert (S * H / T * 34 / 2**20, S * H * 2 / 2**20) == (102.0, 48.0)

    # 2a. Ring Attention：P 段 KV 绕环一周，online softmax 合并后与整段注意力相同。
    world, seq, dim = 4, 16, 8
    q, k, v = (torch.randn(seq, dim, dtype=DTYPE) for _ in range(3))
    for causal in (False, True):
        out, blocks = ring_attention(q, k, v, world, causal)
        full = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=causal)[0]
        torch.testing.assert_close(out, full)
        assert blocks == (world * (world + 1) // 2 if causal else world * world)

    # 2b. 因果掩码下的负载：连续切分时最后一个 rank 的可见 (q, k) 对是第一个的 5.8 倍。
    contiguous_work, zigzag_work = zigzag_balance(seq_len=16, world=4)
    assert contiguous_work == [10, 26, 42, 58] and sum(contiguous_work) == 16 * 17 // 2
    assert zigzag_work == [34, 34, 34, 34]

    # 2c. DeepSpeed-Ulysses：两次 all-to-all，序列分片 → 头分片 → 序列分片。
    heads = 4
    q, k, v = (torch.randn(seq, heads, dim, dtype=DTYPE) for _ in range(3))
    for causal in (False, True):
        out, head_shard_shape = ulysses_attention(q, k, v, world=2, causal=causal)
        full = F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), is_causal=causal
        ).transpose(0, 1)
        torch.testing.assert_close(out, full)
    assert tuple(head_shard_shape) == (seq, heads // 2, dim)
    try:
        ulysses_attention(q, k, v, world=3, causal=False)
    except AssertionError:
        pass
    else:
        raise AssertionError("4 个头不能等分给 3 个 rank，应当报错")

    # 3a. 手算例：8 个 token、4 个专家、top-1，第一选择为 [0,0,0,1,1,2,0,3]。
    choice = torch.tensor([[0], [0], [0], [1], [1], [2], [0], [3]])
    ones = torch.ones(8, 1, dtype=DTYPE)
    dropped = {}
    for factor in (1.0, 1.25, 2.0):
        capacity = math.ceil(8 * 1 / 4 * factor)  # Switch 式 (3)，Megatron get_capacity 取上整
        keep, *_ = capacity_routing(choice, ones, num_experts=4, capacity=capacity)
        dropped[factor] = (capacity, int((~keep).sum()))
    assert dropped == {1.0: (2, 2), 1.25: (3, 1), 2.0: (4, 0)}
    # top-2 时先满足所有第一选择：2 个专家、容量 2，第二选择全被丢弃，但没有 token 完全落空。
    pairs = torch.tensor([[0, 1], [0, 1], [1, 0], [1, 0]])
    keep, *_ = capacity_routing(pairs, torch.ones(4, 2, dtype=DTYPE), num_experts=2, capacity=2)
    assert keep.tolist() == [[True, False]] * 4
    probs = torch.full((8, 4), 0.25, dtype=DTYPE)
    uniform = torch.arange(8).remainder(4)[:, None]
    assert switch_aux_loss(probs, uniform, 4).item() == 1.0
    assert switch_aux_loss(probs, choice, 4).item() == 1.0  # 概率均匀时 f 再偏也只得 1
    skewed = F.one_hot(choice[:, 0], 4).to(DTYPE) * 0.7 + 0.075
    # f = [0.5, 0.25, 0.125, 0.125]，P = [0.425, 0.25, 0.1625, 0.1625]，4 × Σ f·P = 1.2625。
    assert abs(switch_aux_loss(skewed, choice, 4).item() - 1.2625) < 1e-12

    # 3b. 专家并行：32 个 token 均分到 EP=4 个 rank，8 个专家每 rank 2 个，top-2，容量因子 1.0。
    # 路由器随机初始化，丢弃比例只说明机制，不代表训练后的模型。
    tokens, experts_n, ep, top_k, hidden = 32, 8, 4, 2, 6
    x = torch.randn(tokens, hidden, dtype=DTYPE)
    router = torch.randn(hidden, experts_n, dtype=DTYPE)
    probs = (x @ router).softmax(-1)
    gate_vals, choice = probs.topk(top_k, dim=-1)
    gate_vals = gate_vals / gate_vals.sum(-1, keepdim=True)  # GShard 算法 1 第 6、16 行
    experts = [torch.nn.Linear(hidden, hidden, dtype=DTYPE) for _ in range(experts_n)]
    experts = [e.requires_grad_(False) for e in experts]
    shards = [t.chunk(ep) for t in (x, gate_vals, choice)]
    outs, keep, capacity = expert_parallel_moe(*shards, experts, capacity_factor=1.0)
    assert capacity == 2  # 每 rank 8 个 token × top-2 ÷ 8 个专家 × 1.0
    # 稠密参照：逐 token 逐专家直接算，只累加被保留的分配。
    dense = torch.zeros_like(x)
    for s_i, c in keep.nonzero().tolist():
        dense[s_i] += gate_vals[s_i, c] * experts[choice[s_i, c]](x[s_i])
    torch.testing.assert_close(torch.cat(outs), dense)
    n_dropped = int((~keep).sum())
    # 独立计数：每个 rank 上每个专家超出容量的分配数之和。
    overflow = sum(
        max(0, int((c_r == e).sum()) - capacity) for c_r in choice.chunk(ep) for e in range(experts_n)
    )
    assert n_dropped == overflow > 0
    _, keep_wide, _ = expert_parallel_moe(*shards, experts, capacity_factor=experts_n / top_k)
    assert bool(keep_wide.all())  # 容量 = 本地 token 数时不会丢弃

    # 4. 设备网格：16 卡，稠密层 TP=2·CP=2·DP=2·PP=2，MoE 层 ETP=1·EP=4·EDP=2·PP=2。
    dense_sizes = {"tp": 2, "cp": 2, "dp": 2, "pp": 2}
    expert_sizes = {"etp": 1, "ep": 4, "edp": 2, "pp": 2}
    assert rank_groups(dense_sizes, {"cp"})[0] == [0, 2]
    assert rank_groups(dense_sizes, {"dp", "cp"})[0] == [0, 2, 4, 6]
    assert rank_groups(dense_sizes, {"tp", "cp"}) == rank_groups(expert_sizes, {"ep"})
    assert rank_groups(dense_sizes, {"pp"}) == rank_groups(expert_sizes, {"pp"})

    print(
        f"序列并行与整层一致（175B 每层激活 {tp_only / 2**20:.0f}→{tp_sp / 2**20:.0f} MiB）；"
        f"Ring 与 Ulysses 的因果/非因果输出都等于整段注意力，之字形负载 {zigzag_work}、"
        f"连续切分 {contiguous_work}；容量因子 1.0/1.25/2.0 丢弃 "
        f"{[dropped[f][1] for f in (1.0, 1.25, 2.0)]} 个 token，"
        f"EP=4、top-2 例丢弃 {n_dropped}/{tokens * top_k} 个分配，其余与稠密参照一致；"
        f"16 卡的 TP×CP 组与 EP 组重合。"
    )


if __name__ == "__main__":
    main()
