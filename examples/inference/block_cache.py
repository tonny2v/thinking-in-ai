"""用固定大小的完整块演示父前缀怎样参与缓存键。"""

from typing import TypeAlias

Tokens: TypeAlias = tuple[int, ...]
Key: TypeAlias = tuple[Tokens, ...]


def full_block_keys(tokens: Tokens, block_size: int) -> list[Key]:
    # 嵌套前缀序列仅用作教学键。vLLM 对父块哈希、当前块和附加信息计算哈希。
    keys = []
    prefix = ()
    for start in range(0, len(tokens) - block_size + 1, block_size):
        block = tokens[start:start + block_size]
        prefix += (block,)
        keys.append(prefix)
    return keys


def matched_block_tokens(tokens: Tokens, block_size: int, cached: set[Key]) -> int:
    matched = 0
    for key in full_block_keys(tokens, block_size):
        if key not in cached:
            break
        matched += block_size
    return matched


def skippable_prefill_tokens(tokens: Tokens, block_size: int, cached: set[Key]) -> int:
    # vLLM V1 要计算提示末位的 logits，只能在此前的位置里查找完整块。
    return matched_block_tokens(tokens[:-1], block_size, cached)


def main() -> None:
    a = (1, 2, 3, 4, 5, 6, 7, 8)
    b = (1, 2, 3, 4, 5, 9)
    c = (9, 9, 9, 9, 5, 6, 7, 8)
    cached = set(full_block_keys(a, 4))
    # 依次对照部分前缀相同、仅后缀相同，以及同一提示再次到达。
    for name, prompt, expected in [("B", b, (4, 4)), ("C", c, (0, 0)), ("A 再次到达", a, (8, 4))]:
        matched = matched_block_tokens(prompt, 4, cached)
        skipped = skippable_prefill_tokens(prompt, 4, cached)
        assert (matched, skipped) == expected
        print(f"{name} 匹配 {matched} 个位置，本次可跳过 {skipped} 个位置的前向。")
    assert full_block_keys(a, 4)[1] != full_block_keys(c, 4)[1]


if __name__ == "__main__":
    main()
