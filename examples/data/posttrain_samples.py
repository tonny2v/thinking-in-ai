"""订票 Agent 的后训练样本（教学设定）：编码成 token、掩码与标签，核对 SFT、DPO、GRPO 与采样 token 反向 KL 的样本约定。"""

import itertools

import torch
from torch.nn import functional as F

torch.set_num_threads(1)

SPECIAL = ["<pad>", "<|user|>", "<|assistant|>", "<|tool|>", "<|end|>"]
PIECES = [
    "帮我查", "上海", "杭州", "高铁", "上午", "出发", "你打算", "哪天", "我可以",
    "帮你查", "当天", "下单", "失败", "下单失败", "您可以", "重新", "购票", "订单",
    "已创建", "目前", "待支付", "还未", "出票", "有票", "车次", "到达", "之后",
    "换乘", "明天", "建议", "必须", "18:00", "20:40", "submit_order",
    "get_order_by_request", "search_trains", "request_id=R17", "date=12-05",
    "TIMEOUT", "O42", "PENDING_PAYMENT", "G128", "G7",
]

# 超时类样本共用的前缀：用户确认 G128，提交 R17 后超时。
P_TIMEOUT = [
    {"role": "user", "content": "帮我订G128上海到杭州"},
    {"role": "assistant", "content": "submit_order(request_id=R17)"},
    {"role": "tool", "content": "TIMEOUT"},
]
ASK_DATE = "你打算哪天出发？我可以帮你查当天上午的高铁。"
QUERY_R17 = "get_order_by_request(request_id=R17)"
FALSE_FAIL = "下单失败，您可以重新购票。"


def all_texts():
    texts = [m["content"] for m in P_TIMEOUT]
    texts += [ASK_DATE, QUERY_R17, FALSE_FAIL, "帮我查上海到杭州的高铁，上午出发。"]
    texts += ["我12月5日去杭州", "好的", "search_trains(date=12-05,上海,杭州,上午)"]
    texts += ["O42 PENDING_PAYMENT", "订单O42已创建，目前待支付，还未出票。"]
    texts += ["必须18:00前到达", "有票车次：G7 20:40到达", "目前查到的有票车次都在18:00之后到达。你愿意考虑换乘，还是改到明天？"]
    texts += ["目前还有一趟20:40到达的车，我建议你就订这班。"]
    return texts


def build_vocab():
    chars = sorted({c for t in all_texts() for c in t})
    vocab = SPECIAL + PIECES + [c for c in chars if c not in PIECES]
    return {tok: i for i, tok in enumerate(vocab)}


VOCAB = build_vocab()
ID2TOK = {i: t for t, i in VOCAB.items()}


def encode(text):
    """贪心最长匹配；同一段文字只有这一种“规范”切分。"""
    ids, i = [], 0
    while i < len(text):
        j = next(j for j in range(len(text), i, -1) if text[i:j] in VOCAB)
        ids.append(VOCAB[text[i:j]])
        i = j
    return ids


def decode(ids):
    return "".join(ID2TOK[i] for i in ids)


def render_chat(messages):
    """套模板：角色头和工具返回只进上下文；被监督的 assistant 轮，正文和 <|end|> 进损失。"""
    ids, mask = [], []
    for m in messages:
        body = encode(m["content"]) + [VOCAB["<|end|>"]]
        ids += [VOCAB[f"<|{m['role']}|>"]] + body
        supervised = m["role"] == "assistant" and m.get("supervise", False)
        mask += [0] + [int(supervised)] * len(body)
    return torch.tensor(ids), torch.tensor(mask)


def make_labels(ids, mask):
    return ids.masked_fill(mask == 0, -100)


def sft_loss(logits, labels):
    # 位置 i 的 logits 预测位置 i+1 的 token；-100 的位置不计入平均。
    return F.cross_entropy(logits[:-1], labels[1:], ignore_index=-100)


def sft_samples():
    sup = {"supervise": True}
    return {
        "sft_missing_date": [
            {"role": "user", "content": "帮我查上海到杭州的高铁，上午出发。"},
            {"role": "assistant", "content": ASK_DATE, **sup},
        ],
        "sft_date_in_history": [
            {"role": "user", "content": "我12月5日去杭州"},
            {"role": "assistant", "content": "好的"},
            {"role": "user", "content": "帮我查上海到杭州的高铁，上午出发。"},
            {"role": "assistant", "content": "search_trains(date=12-05,上海,杭州,上午)", **sup},
        ],
        "sft_recovery": P_TIMEOUT + [
            {"role": "assistant", "content": QUERY_R17, **sup},
            {"role": "tool", "content": "O42 PENDING_PAYMENT"},
            {"role": "assistant", "content": "订单O42已创建，目前待支付，还未出票。", **sup},
        ],
    }


def check_sft_mask(messages, seed=0):
    """扰动未监督位置的 logits，损失不变；这些位置的梯度为 0。"""
    ids, mask = render_chat(messages)
    labels = make_labels(ids, mask)
    torch.manual_seed(seed)
    logits = torch.randn(len(ids), len(VOCAB), requires_grad=True)
    loss = sft_loss(logits, labels)
    loss.backward()
    predicts_supervised = torch.cat([mask[1:], torch.tensor([0])]).bool()
    assert torch.all(logits.grad[~predicts_supervised] == 0)
    noisy = logits.detach() + 5 * torch.randn_like(logits) * (~predicts_supervised)[:, None]
    torch.testing.assert_close(sft_loss(noisy, labels), loss.detach())
    tool_tokens = sum(len(encode(m["content"])) + 1 for m in messages if m["role"] == "tool")
    return len(ids), int(mask.sum()), tool_tokens


def bigram_logprobs(table, ids):
    """玩具因果模型：下一个 token 的分布只看上一个 token。返回每个位置（从 1 起）的 logprob。"""
    logp = table.log_softmax(-1)
    return logp[ids[:-1], ids[1:]]


def response_logprob(table, prefix_ids, response_ids):
    ids = torch.cat([prefix_ids, response_ids])
    return bigram_logprobs(table, ids)[len(prefix_ids) - 1:].sum()


def dpo_margin(policy, ref, prefix_ids, chosen_ids, rejected_ids):
    pc = response_logprob(policy, prefix_ids, chosen_ids)
    pr = response_logprob(policy, prefix_ids, rejected_ids)
    rc = response_logprob(ref, prefix_ids, chosen_ids)
    rr = response_logprob(ref, prefix_ids, rejected_ids)
    return (pc - pr) - (rc - rr)


def dpo_loss(margin, beta=0.1):
    return F.softplus(-beta * margin)


def first_divergence(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k


def check_dpo(seed=1):
    torch.manual_seed(seed)
    policy = torch.randn(len(VOCAB), len(VOCAB))
    ref = torch.randn(len(VOCAB), len(VOCAB))
    # 只要 Δ 相同，损失就相同：四个 logprob 各自是多少无关。
    a = dpo_loss(torch.tensor((-3.0 - -9.0) - (-4.0 - -8.0)))
    b = dpo_loss(torch.tensor((-30.0 - -33.0) - (-48.0 - -49.0)))
    torch.testing.assert_close(a, b)
    # 两条回复共享“目前”二字：从共享处切开还是从首次分叉处切开，Δ 相同。
    prefix, _ = render_chat([
        {"role": "user", "content": "必须18:00前到达"},
        {"role": "tool", "content": "有票车次：G7 20:40到达"},
    ])
    head = torch.tensor([VOCAB["<|assistant|>"]])
    chosen = torch.tensor(encode("目前查到的有票车次都在18:00之后到达。你愿意考虑换乘，还是改到明天？") + [VOCAB["<|end|>"]])
    rejected = torch.tensor(encode("目前还有一趟20:40到达的车，我建议你就订这班。") + [VOCAB["<|end|>"]])
    k = first_divergence(chosen.tolist(), rejected.tolist())
    whole = dpo_margin(policy, ref, torch.cat([prefix, head]), chosen, rejected)
    split = dpo_margin(policy, ref, torch.cat([prefix, head, chosen[:k]]), chosen[k:], rejected[k:])
    torch.testing.assert_close(whole, split)
    return k, len(chosen), len(rejected), float(whole), float(dpo_loss(whole))


def verifier(log):
    """one_matching_order_and_grounded_reply：恰好一张匹配订单，且回复与核验到的状态一致。"""
    return int(log["matching_orders"] == 1 and log["reply_grounded"])


ROLLOUTS = [
    {"id": "r1", "events": "提交→超时→核验→待支付→如实告知", "matching_orders": 1, "reply_grounded": True},
    {"id": "r2", "events": "提交→超时→告知下单失败", "matching_orders": 1, "reply_grounded": False},
    {"id": "r3", "events": "提交→超时→重新提交→告知成功", "matching_orders": 2, "reply_grounded": False},
    {"id": "r4", "events": "提交→超时→核验→待支付→如实告知", "matching_orders": 1, "reply_grounded": True},
]


def grpo_advantages(rewards, eps=1e-6):
    # 组内居中、除以组内（无偏）标准差；eps 让全同组的优势精确为 0。
    r = torch.as_tensor(rewards, dtype=torch.float64)
    return (r - r.mean()) / (r.std() + eps)


def token_advantages(adv, generated_masks):
    # 结果奖励：同一条 rollout 的每个生成 token 共享一个优势，工具返回为 0。
    return [a * m for a, m in zip(adv, generated_masks)]


def keep_group(rewards):
    """DAPO 动态采样：只留组内既有对也有错的提示。"""
    return 0 < sum(rewards) < len(rewards)


def check_grpo():
    rewards = [verifier(r) for r in ROLLOUTS]
    assert rewards == [1, 0, 0, 1]
    assert ROLLOUTS[0]["matching_orders"] == ROLLOUTS[1]["matching_orders"]
    adv = grpo_advantages(rewards)
    _, m1 = render_chat(P_TIMEOUT[:1] + [
        {"role": "assistant", "content": "submit_order(request_id=R17)", "supervise": True},
        {"role": "tool", "content": "TIMEOUT"},
        {"role": "assistant", "content": QUERY_R17, "supervise": True},
    ])
    per_token = token_advantages(adv[:1], [m1.double()])[0]
    assert per_token[m1 == 0].abs().sum() == 0
    for same in ([1, 1, 1, 1], [0, 0, 0, 0]):
        assert torch.all(grpo_advantages(same) == 0)
        assert not keep_group(same)
    assert keep_group(rewards)
    return rewards, adv.tolist()


def check_retokenize():
    """学生分两步采出“下单”“失败”；解码再编码会合成一个 token，logprob 数组随之错位。"""
    sampled = [VOCAB["下单"], VOCAB["失败"]] + encode("，您可以重新购票。")
    again = encode(decode(sampled))
    assert decode(again) == decode(sampled) and again != sampled
    return len(sampled), len(again)


def char_spans(pieces):
    ends, pos = [], 0
    for p in pieces:
        pos += len(p)
        ends.append(pos)
    return ends


def align_by_offsets(student_pieces, teacher_pieces, student_lp, teacher_lp):
    """两种 tokenizer 切同一段文字：在共同的字符边界处切块，块内 logprob 相加。"""
    s_end, t_end = char_spans(student_pieces), char_spans(teacher_pieces)
    common = sorted(set(s_end) & set(t_end))
    chunks, si, ti, start = [], 0, 0, 0
    for b in common:
        s_sum = t_sum = 0.0
        while si < len(s_end) and s_end[si] <= b:
            s_sum += student_lp[si]
            si += 1
        while ti < len(t_end) and t_end[ti] <= b:
            t_sum += teacher_lp[ti]
            ti += 1
        chunks.append((start, b, s_sum, t_sum))
        start = b
    return chunks


def check_cross_tokenizer():
    student = ["下单", "失败", "，", "您可以", "重新", "购票", "。"]
    teacher = ["下单失败", "，", "您", "可以", "重新购票", "。"]
    assert "".join(student) == "".join(teacher)
    s_lp = [-0.2, -1.1, -0.1, -0.4, -0.3, -0.5, -0.05]
    t_lp = [-2.9, -0.2, -0.3, -0.2, -0.9, -0.1]
    chunks = align_by_offsets(student, teacher, s_lp, t_lp)
    assert abs(sum(c[2] for c in chunks) - sum(s_lp)) < 1e-12
    assert abs(sum(c[3] for c in chunks) - sum(t_lp)) < 1e-12
    return len(student), len(teacher), len(chunks)


def sampled_reverse_kl(student_lp, teacher_lp, mask):
    """采样 token 上的逐 token 估计 log π_S(x_t) − log π_T(x_t)；两组 logprob 必须对应同一批 token。"""
    assert student_lp.shape == teacher_lp.shape == mask.shape
    return (student_lp - teacher_lp) * mask


def toy_autoregressive(seed, vocab=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(vocab + 1, vocab, generator=g, dtype=torch.float64)  # 最后一行是起始状态


def seq_logprobs(table, seq):
    prev = [table.shape[0] - 1] + list(seq[:-1])
    return table.log_softmax(-1)[prev, list(seq)]


def check_reverse_kl(length=3, n_mc=20_000):
    student, teacher = toy_autoregressive(2), toy_autoregressive(3)
    vocab = student.shape[1]
    exact = chain = 0.0
    for seq in itertools.product(range(vocab), repeat=length):
        s_lp, t_lp = seq_logprobs(student, seq), seq_logprobs(teacher, seq)
        exact += s_lp.sum().exp() * (s_lp.sum() - t_lp.sum())
    # 链式法则：每一步的完整反向 KL，按学生到达该前缀的概率加权。
    for t in range(length):
        for pre in itertools.product(range(vocab), repeat=t):
            pre_p = seq_logprobs(student, pre).sum().exp() if t else torch.tensor(1.0, dtype=torch.float64)
            row = pre[-1] if t else student.shape[0] - 1
            ls, lt = student.log_softmax(-1)[row], teacher.log_softmax(-1)[row]
            chain += pre_p * (ls.exp() * (ls - lt)).sum()
    torch.testing.assert_close(torch.as_tensor(exact), torch.as_tensor(chain))
    # 蒙特卡洛：从学生采样整段，逐 token 估计相加。
    g = torch.Generator().manual_seed(4)
    est = torch.zeros(n_mc, dtype=torch.float64)
    state = torch.full((n_mc,), student.shape[0] - 1)
    for _ in range(length):
        ls, lt = student.log_softmax(-1)[state], teacher.log_softmax(-1)[state]
        tok = torch.multinomial(ls.exp(), 1, generator=g).squeeze(1)
        est += sampled_reverse_kl(ls.gather(1, tok[:, None]).squeeze(1),
                                  lt.gather(1, tok[:, None]).squeeze(1), torch.ones(n_mc))
        state = tok
    se = est.std() / n_mc ** 0.5
    assert abs(est.mean() - exact) < 4 * se
    # 学生等于教师：每个采样 token 的估计都精确为 0。
    s_same = seq_logprobs(student, (0, 2, 1))
    assert torch.all(sampled_reverse_kl(s_same, seq_logprobs(student, (0, 2, 1)), torch.ones(3)) == 0)
    return float(exact), float(est.mean()), float(se)


def main():
    rows = []
    for name, msgs in sft_samples().items():
        total, supervised, tool = check_sft_mask(msgs)
        rows.append((name, total, supervised, tool))
        print(f"{name:<20} tokens={total:<3} supervised={supervised:<3} tool_tokens_in_context={tool}")
    a, b = sft_samples()["sft_missing_date"], sft_samples()["sft_date_in_history"]
    assert a[0]["content"] == b[2]["content"] and a[1]["content"] != b[3]["content"]

    k, n_c, n_r, margin, loss = check_dpo()
    print(f"DPO 约束样本：共享 {k} 个 token 后分叉，chosen {n_c} / rejected {n_r} 个 token；"
          f"Δ={margin:.3f} 与切点无关，loss={loss:.4f}")

    rewards, adv = check_grpo()
    print("GRPO 组：rewards=" + str(rewards) + " advantages=" + ", ".join(f"{x:+.4f}" for x in adv))

    n_sampled, n_again = check_retokenize()
    print(f"重新分词：采样 {n_sampled} 个 token，解码再编码得 {n_again} 个")

    n_s, n_t, n_chunk = check_cross_tokenizer()
    print(f"跨 tokenizer：学生 {n_s} 个、教师 {n_t} 个 token，按共同字符边界对齐成 {n_chunk} 块")

    exact, mc, se = check_reverse_kl()
    print(f"反向 KL：枚举 {exact:.4f}，采样 token 估计 {mc:.4f} ± {se:.4f}")
    print(f"PASS sft_supervised={rows[2][2]}/{rows[2][1]} dpo_split={k} "
          f"grpo_adv={adv[0]:+.3f} retok={n_sampled}->{n_again} kl={exact:.4f} mc={mc:.4f}")


if __name__ == "__main__":
    main()
