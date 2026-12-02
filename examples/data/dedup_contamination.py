"""一页教学网页走过 C4/Gopher 规则、去重、打包与 FIM；合成文档集上 MinHash+LSH 对照精确 Jaccard；n-gram 污染检测。"""

import hashlib
import itertools
import random
import re
from collections import defaultdict

import numpy as np
import torch

torch.set_num_threads(1)

MERSENNE = (1 << 31) - 1  # 素数模；a·x 的乘积小于 2^62，uint64 不溢出
STOP_WORDS = {"the", "be", "to", "of", "and", "that", "have", "with"}


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def shingles(tokens, k):
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a or b else 1.0


def stable_hash(text):
    # Python 自带 hash() 对 str 每次进程随机加盐，这里用固定的 blake2b。
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")


def gopher_quality_flags(text):
    """返回 Gopher MassiveWeb 规则中被触发的条目（Rae 等 2021，附录 A.1.1）。"""
    tokens = text.split()
    lines = [line for line in text.splitlines() if line.strip()]
    flags = []
    if not 50 <= len(tokens) <= 100_000:
        flags.append("word_count")
    if tokens and not 3 <= sum(map(len, tokens)) / len(tokens) <= 10:
        flags.append("mean_word_length")
    for symbol in ("#", "..."):
        if tokens and text.count(symbol) / len(tokens) > 0.1:
            flags.append(f"symbol_ratio{symbol}")
    if lines and sum(l.lstrip().startswith(("-", "*", "•")) for l in lines) / len(lines) > 0.9:
        flags.append("bullet_lines")
    if lines and sum(l.rstrip().endswith(("...", "…")) for l in lines) / len(lines) > 0.3:
        flags.append("ellipsis_lines")
    if tokens and sum(any(c.isalpha() for c in t) for t in tokens) / len(tokens) < 0.8:
        flags.append("alphabetic")
    if len(STOP_WORDS & set(words(text))) < 2:
        flags.append("stop_words")
    return flags


C4_POLICY = ("terms of use", "privacy policy", "cookie policy", "uses cookies", "use of cookies", "use cookies")


def c4_clean(page):
    """C4 的行级与页级规则（Raffel 等 2020，§2.2）；页被整页丢弃时返回 None。"""
    lowered = page.lower()
    if "lorem ipsum" in lowered or "{" in page:
        return None
    kept = []
    for line in page.splitlines():
        line = line.strip()
        low = line.lower()
        if not line.endswith((".", "!", "?", '"')) or len(line.split()) < 5:
            continue
        if "javascript" in low or any(p in low for p in C4_POLICY):
            continue
        kept.append(line)
    sentences = sum(len(re.findall(r"[.!?](?:\s|$)", line)) for line in kept)
    return "\n".join(kept) if sentences >= 3 else None


def minhash_signatures(shingle_sets, num_hashes, seed=0):
    """每个文档一行签名：对 num_hashes 个随机线性哈希分别取最小值。"""
    rng = np.random.default_rng(seed)
    a = rng.integers(1, MERSENNE, size=num_hashes, dtype=np.uint64)
    c = rng.integers(0, MERSENNE, size=num_hashes, dtype=np.uint64)
    signatures = np.empty((len(shingle_sets), num_hashes), dtype=np.uint64)
    for row, items in enumerate(shingle_sets):
        x = np.array([stable_hash(s) % MERSENNE for s in items], dtype=np.uint64)
        signatures[row] = ((np.outer(x, a) + c) % MERSENNE).min(axis=0)
    return signatures


def lsh_candidates(signatures, bands, rows):
    """把签名切成 bands 段、每段 rows 个值；任一段完全相同即成为候选对。"""
    assert signatures.shape[1] == bands * rows
    candidates = set()
    for band in range(bands):
        buckets = defaultdict(list)
        block = signatures[:, band * rows : (band + 1) * rows]
        for doc, key in enumerate(map(bytes, block)):
            buckets[key].append(doc)
        for docs in buckets.values():
            candidates.update(itertools.combinations(docs, 2))
    return candidates


def s_curve(similarity, bands, rows):
    return 1.0 - (1.0 - similarity**rows) ** bands


def make_corpus(rng, num_sources=150, copies=3, length=200, vocab=5000):
    """每篇源文档派生若干近重复副本，逐词替换率不同，使精确 Jaccard 铺满 0 到 1。"""
    zipf = 1.0 / np.arange(1, vocab + 1) ** 1.1
    zipf /= zipf.sum()
    lexicon = [f"w{i}" for i in range(vocab)]
    docs = []
    for _ in range(num_sources):
        base = list(rng.choice(lexicon, size=length, p=zipf))
        docs.append(base)
        for _ in range(copies):
            rate = rng.uniform(0.0, 0.12)
            docs.append([rng.choice(lexicon, p=zipf) if rng.random() < rate else w for w in base])
    return docs


def dedup_experiment(k=5, bands=14, rows=8, threshold=0.75, seed=0):
    rng = np.random.default_rng(seed)
    docs = make_corpus(rng)
    sets = [shingles(d, k) for d in docs]
    exact = {
        (i, j): jaccard(sets[i], sets[j]) for i, j in itertools.combinations(range(len(sets)), 2)
    }
    signatures = minhash_signatures(sets, bands * rows, seed=seed)
    candidates = lsh_candidates(signatures, bands, rows)
    true_pairs = {p for p, s in exact.items() if s >= threshold}
    recall = len(candidates & true_pairs) / len(true_pairs)
    precision = len(candidates & true_pairs) / len(candidates)
    # 按精确 Jaccard 分箱，比较经验候选率与理论 S 曲线。
    edges = np.linspace(0.0, 1.0, 11)
    curve = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        pairs = [p for p, s in exact.items() if lo <= s < hi and s > 0]
        if len(pairs) >= 30:
            mid = float(np.mean([exact[p] for p in pairs]))
            observed = sum(p in candidates for p in pairs) / len(pairs)
            expected = float(np.mean([s_curve(exact[p], bands, rows) for p in pairs]))
            curve.append((round(lo, 1), len(pairs), mid, observed, expected))
    # MinHash 估计 = 两行签名逐位相等的比例；它是 Jaccard 的无偏估计。
    near = [p for p, s in exact.items() if s > 0]
    est = np.array([(signatures[i] == signatures[j]).mean() for i, j in near])
    true = np.array([exact[p] for p in near])
    return {
        "docs": len(docs),
        "all_pairs": len(exact),
        "candidates": len(candidates),
        "true_pairs": len(true_pairs),
        "recall": recall,
        "precision": precision,
        "curve": curve,
        "bias": float((est - true).mean()),
        "rmse": float(np.sqrt(((est - true) ** 2).mean())),
    }


def exact_hash_dedup(texts):
    """规范化（小写、合并空白）后整篇哈希，只能抓住逐字相同的副本。"""
    seen, kept = set(), []
    for text in texts:
        key = stable_hash(" ".join(words(text)))
        if key not in seen:
            seen.add(key)
            kept.append(text)
    return kept


def pack_documents(docs, seq_len, eos):
    """文档各自末尾加 EOS 后首尾相接，切成等长窗口；同时记录每个位置属于哪篇文档。"""
    stream, owner = [], []
    for doc_id, tokens in enumerate(docs):
        stream += list(tokens) + [eos]
        owner += [doc_id] * (len(tokens) + 1)
    usable = len(stream) // seq_len * seq_len  # 尾部不足一个窗口的部分留给下一批
    windows = [stream[i : i + seq_len] for i in range(0, usable, seq_len)]
    owners = [owner[i : i + seq_len] for i in range(0, usable, seq_len)]
    return windows, owners


def document_causal_mask(owner):
    """位置 i 只能看到同一文档里 j ≤ i 的位置。"""
    ids = torch.tensor(owner)
    same_doc = ids[:, None] == ids[None, :]
    causal = torch.ones(len(owner), len(owner), dtype=torch.bool).tril()
    return same_doc & causal


def fim_psm(text, rng):
    """Bavarian 等 2022 的 PSM 格式：在字符层面随机切三段，中段挪到最后。"""
    i, j = sorted(rng.sample(range(len(text) + 1), 2))
    prefix, middle, suffix = text[:i], text[i:j], text[j:]
    return f"<PRE>{prefix}<SUF>{suffix}<MID>{middle}<EOT>"


def batch_source_tokens(weights, batch_tokens):
    """按配比抽样时，一个 batch 中各来源 token 数的期望。"""
    return {name: w * batch_tokens for name, w in weights.items()}


def build_ngram_index(train_docs, n):
    """n-gram → 出现它的训练文档数（每篇只计一次）。"""
    counts = defaultdict(int)
    for doc in train_docs:
        for gram in shingles(words(doc), n):
            counts[gram] += 1
    return counts


def flag_contaminated(test_items, index, n, max_doc_freq=None):
    """任一 n-gram 在训练集出现即判为脏；可忽略出现在过多文档里的 n-gram（GPT-3 附录 C 取 10）。"""
    flags = []
    for item in test_items:
        grams = shingles(words(item), n) or {" ".join(words(item))}
        hit = any(
            0 < index.get(g, 0) and (max_doc_freq is None or index[g] <= max_doc_freq)
            for g in grams
        )
        flags.append(hit)
    return flags


def paraphrase(text, rng, every=6):
    """每隔 every 个词换一个同义占位词，使任何 13 个连续词都不完整保留。"""
    tokens = text.split()
    return " ".join(f"{t}x" if i % every == every - 1 else t for i, t in enumerate(tokens))


def contamination_experiment(n=13, seed=1):
    rng = random.Random(seed)
    lexicon = [f"v{i}" for i in range(3000)]
    template = "read the passage below and choose the single best answer from the four options given"
    tests = [template + " " + " ".join(rng.choices(lexicon, k=30)) for _ in range(200)]
    filler = lambda m: " ".join(rng.choices(lexicon, k=m))
    verbatim, paraphrased, clean = tests[:40], tests[40:80], tests[80:]
    train = [filler(120) for _ in range(800)]
    # 模板句本身在大量网页里出现，是 GPT-3 所说的"常见短语"型误报来源。
    train += [filler(40) + " " + template + " " + filler(40) for _ in range(50)]
    train += [filler(50) + " " + t + " " + filler(50) for t in verbatim]
    train += [filler(50) + " " + paraphrase(t, rng) + " " + filler(50) for t in paraphrased]
    index = build_ngram_index(train, n)
    results = {}
    for name, cutoff in (("no_cutoff", None), ("cutoff_10", 10)):
        flags = flag_contaminated(tests, index, n, cutoff)
        results[name] = {
            "verbatim_recall": sum(flags[:40]) / 40,
            "paraphrase_recall": sum(flags[40:80]) / 40,
            "clean_false_positive": sum(flags[80:]) / len(clean),
        }
    return results


RAW_PAGE = """Home | News | Sports | Contact
Please enable JavaScript to view this page.
City council approves new bike lanes
The city council voted on Tuesday to add twelve kilometers of protected bike lanes downtown.
Supporters said the lanes would make cycling safer for commuters, and the plan will be paid for from the transport budget.
Construction is expected to begin in the spring and to finish before the end of the year.
This site uses cookies. Read our privacy policy.
Share this article"""

MIRROR_PAGE = """Bike lanes approved
The city council voted on Tuesday to add twelve kilometers of protected bike lanes downtown.
Supporters said the lanes would make cycling safer for commuters, and the plan will be paid for from the transport budget.
Work should start in the spring and the lanes should open before the end of the year."""


def trace_page():
    """一页教学网页依次经过 C4 规则、Gopher 规则与 5-gram 近重复判定。"""
    cleaned = c4_clean(RAW_PAGE)
    flags = gopher_quality_flags(cleaned)
    mirror = c4_clean(MIRROR_PAGE)
    j = jaccard(shingles(words(cleaned), 5), shingles(words(mirror), 5))
    return cleaned, flags, j


def hand_example():
    a = "the model learns from the data it is given"
    b = "the model learns from the text it is given"
    sa, sb = shingles(words(a), 3), shingles(words(b), 3)
    return len(sa), len(sa & sb), jaccard(sa, sb)


def main():
    size, shared, j = hand_example()
    assert (size, shared) == (7, 4) and abs(j - 0.4) < 1e-12
    for s, expected in ((0.7, 0.56), (0.75, 0.77), (0.8, 0.92), (0.85, 0.988)):
        assert abs(s_curve(s, 14, 8) - expected) < 0.006  # FineWeb 附录 E.1 的四个数
    print(f"hand example: 3-gram J = {j:.2f}; P(candidate | J=0.4) = {s_curve(0.4, 14, 8):.4f}")

    cleaned, flags, j_page = trace_page()
    assert cleaned.count("\n") == 2 and flags == []  # 菜单、标题、JS 提示、cookie 行被删，剩 3 行正文
    print(f"page trace: C4 keeps {cleaned.count(chr(10)) + 1} lines, {len(cleaned.split())} words; "
          f"Gopher flags {flags}; 5-gram J with mirror = {j_page:.3f}; "
          f"P(candidate) = {s_curve(j_page, 14, 8):.3f}")

    eos = -1
    docs = [[10, 11, 12, 13, 14], [20, 21, 22], [30, 31, 32, 33, 34, 35, 36]]
    windows, owners = pack_documents(docs, seq_len=8, eos=eos)
    assert windows == [[10, 11, 12, 13, 14, eos, 20, 21], [22, eos, 30, 31, 32, 33, 34, 35]]
    mask = document_causal_mask(owners[0])
    assert not mask[6, :6].any() and mask[7, 6:8].all()  # 第二篇文档的位置看不到第一篇
    # 文档掩码下，打包后某篇文档的注意力输出与它单独计算时逐位相同。
    torch.manual_seed(0)
    q = k = v = torch.randn(8, 4)
    packed = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    alone = torch.nn.functional.scaled_dot_product_attention(q[6:], k[6:], v[6:], is_causal=True)
    torch.testing.assert_close(packed[6:], alone)
    leaked = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert not torch.allclose(leaked[6:], alone)
    print(f"packing: windows {windows}; doc-masked attention matches standalone, plain causal does not")

    fim = fim_psm("def add(a, b):\n    return a + b\n", random.Random(3))
    pre, rest = fim[len("<PRE>"):].split("<SUF>")
    suf, rest = rest.split("<MID>")
    mid = rest.removesuffix("<EOT>")
    assert pre + mid + suf == "def add(a, b):\n    return a + b\n"
    print(f"fim: {fim!r}")

    mix = {"general": 0.50, "math_reasoning": 0.25, "code": 0.17, "multilingual": 0.08}
    per_batch = batch_source_tokens(mix, 16 * 2**20)
    assert abs(sum(per_batch.values()) - 16 * 2**20) < 1e-6
    print("batch of 16M tokens:", {k: f"{v / 2**20:.2f}M" for k, v in per_batch.items()})

    prose = (
        "The committee met on Tuesday to review the budget. Members agreed that the plan "
        "should be revised, and they asked the staff to prepare two options with costs. "
        "The chair noted that the deadline is next month and that public comments will be "
        "collected online. A final vote is expected after the comment period has closed."
    )
    spam = "\n".join(f"- cheap flights {c} best deals" for c in ("paris", "rome", "oslo")) * 6
    assert gopher_quality_flags(prose) == []
    assert {"bullet_lines", "stop_words"} <= set(gopher_quality_flags(spam))
    print("gopher flags: prose", gopher_quality_flags(prose), "spam", gopher_quality_flags(spam))

    copies = ["The Data  is given.", "the data is given", "The data is given!", "The data was given."]
    kept = exact_hash_dedup(copies)
    assert len(kept) == 2  # 大小写、空白、标点差异被规范化；换一个词就不再相同
    print(f"exact hash dedup: {len(copies)} -> {len(kept)}")

    d = dedup_experiment()
    print(
        f"dedup: {d['docs']} docs, {d['all_pairs']} pairs, LSH candidates {d['candidates']}, "
        f"true pairs (J>=0.75) {d['true_pairs']}"
    )
    print(f"  recall {d['recall']:.3f}, precision {d['precision']:.3f}")
    print(f"  minhash estimate bias {d['bias']:+.4f}, rmse {d['rmse']:.4f} (1/sqrt(112)/2 = {0.5 / 112**0.5:.4f})")
    print("  bin  pairs  meanJ  observed  S-curve")
    for lo, count, mid, observed, expected in d["curve"]:
        print(f"  {lo:.1f}  {count:5d}  {mid:.3f}  {observed:.3f}     {expected:.3f}")
        assert abs(observed - expected) < 4 * np.sqrt(expected * (1 - expected) / count) + 0.02
    assert d["recall"] > 0.85 and d["candidates"] < 0.05 * d["all_pairs"]
    assert abs(d["bias"]) < 0.01 and d["rmse"] < 0.5 / 112**0.5 + 0.01

    c = contamination_experiment()
    for name, r in c.items():
        print(
            f"contamination[{name}]: verbatim recall {r['verbatim_recall']:.2f}, "
            f"paraphrase recall {r['paraphrase_recall']:.2f}, "
            f"clean false positive {r['clean_false_positive']:.2f}"
        )
    assert c["no_cutoff"]["clean_false_positive"] == 1.0  # 共享模板句让每条题都"撞上"
    r = c["cutoff_10"]
    # 剩下的误报来自"模板句尾 12 词 + 题目首词"恰与某道已泄露题相同的 13-gram。
    assert r["verbatim_recall"] == 1.0 and r["paraphrase_recall"] == 0.0 and r["clean_false_positive"] < 0.05

    print(
        f"dedup_contamination PASS: LSH recall {d['recall']:.3f} precision {d['precision']:.3f} "
        f"on {d['candidates']}/{d['all_pairs']} pairs; 13-gram verbatim recall 1.00, paraphrase 0.00"
    )


if __name__ == "__main__":
    main()
