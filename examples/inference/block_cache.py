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


def main() -> None:
    a = (1, 2, 3, 4, 5, 6, 7, 8)
    b = (1, 2, 3, 4, 5, 9)
    c = (9, 9, 9, 9, 5, 6, 7, 8)
    cached = set(full_block_keys(a, 4))
    assert matched_block_tokens(b, 4, cached) == 4
    assert matched_block_tokens(c, 4, cached) == 0
    assert full_block_keys(a, 4)[1] != full_block_keys(c, 4)[1]
    print("B 共享前 5 个 token，教学块大小为 4，可复用 4 个。C 只有后缀相同，不能复用前缀缓存。")


if __name__ == "__main__":
    main()
