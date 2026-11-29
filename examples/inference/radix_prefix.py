"""复算两条请求的最长共同前缀及其在压缩树上的分支。"""

Tokens = tuple[int, ...]


def split_edge(cached: Tokens, incoming: Tokens) -> tuple[Tokens, Tokens, Tokens]:
    # 只演示压缩树的一条边遇到新请求时怎样分裂。
    common_length = 0
    for old, new in zip(cached, incoming):
        if old != new:
            break
        common_length += 1
    return cached[:common_length], cached[common_length:], incoming[common_length:]


def main() -> None:
    a = (1, 2, 3, 4, 5, 6, 7, 8)
    b = (1, 2, 3, 4, 5, 9)
    shared, old_branch, new_branch = split_edge(a, b)
    assert (shared, old_branch, new_branch) == ((1, 2, 3, 4, 5), (6, 7, 8), (9,))
    assert shared + old_branch == a and shared + new_branch == b
    print("共享边", shared, "已有分支", old_branch, "新增分支", new_branch)
    for page_size in (1, 4):
        # 演示页边界对复用量的限制，跟具体部署的配置和后端有关。
        reusable = len(shared) // page_size * page_size
        print(f"每页 {page_size} 个位置时，可复用 {reusable} 个位置。")


if __name__ == "__main__":
    main()
