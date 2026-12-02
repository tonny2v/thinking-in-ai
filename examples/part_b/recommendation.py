"""简化的非 softmax 汇集与残差量化；不代表完整 HSTU/TIGER 工程。"""

import torch
from torch import nn


class GatedHistory(nn.Module):
    def __init__(self, width=32):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.qkvu = nn.Linear(width, 4 * width)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, width)

    def forward(self, x):
        """先在历史位置间汇集，再用本位置门控加工；上三角始终屏蔽。"""
        q, k, v, u = self.qkvu(x).chunk(4, -1)
        # 权重没有 softmax 归一化，不应当作概率解释。
        score = (q @ k.transpose(-1, -2)) / q.size(-1) ** 0.5
        n = x.size(1)
        # Simplified relative-position bias; actual HSTU also models time.
        distance = (
            torch.arange(n, device=x.device)[:, None]
            - torch.arange(n, device=x.device)[None]
        ).abs()
        weight = nn.functional.silu(score - 0.01 * distance)
        weight = weight.masked_fill(
            torch.ones(n, n, device=x.device, dtype=torch.bool).triu(1), 0
        )
        return x + self.out(self.norm(weight @ v) * nn.functional.silu(u))


def fit_codebook(x, size, steps=10):
    """在当前残差上做几步 k-means 得到码本（RQ-Kmeans 式做法）；不训练自编码器。"""
    book = x[torch.randperm(len(x))[:size]].clone()
    for _ in range(steps):
        code = torch.cdist(x, book).argmin(-1)
        for k in range(size):
            if (code == k).any():
                book[k] = x[code == k].mean(0)
    return book


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    items = nn.Embedding(24, 32)
    block = GatedHistory().eval()
    ids = torch.randint(1, 24, (4, 8))
    h = block(items(ids))
    changed = ids.clone()
    changed[:, 4:] = 0
    torch.testing.assert_close(h[:, :4], block(items(changed))[:, :4])
    scores = h[:, :-1] @ items.weight.T
    loss = nn.functional.cross_entropy(
        scores.flatten(0, 1), ids[:, 1:].flatten()
    )
    loss.backward()
    assert items.weight.grad.abs().sum() > 0
    vectors = torch.randn(24, 8)
    # 残差量化：每一级只编码上一级尚未解释的残差。
    # 码本由残差聚类得到，向量本身随机，码字不代表学到了语义。
    residual = vectors.clone()
    codes, errors = [], [residual.square().sum(-1).mean()]
    for _ in range(2):
        book = fit_codebook(residual, 4)
        code = torch.cdist(residual, book).argmin(-1)
        codes.append(code)
        residual = residual - book[code]
        errors.append(residual.square().sum(-1).mean())
    codes = torch.stack(codes, 1)
    assert errors[0] > errors[1] > errors[2]  # 逐级重建误差下降
    # 只解码目录中合法的前缀；碰撞映射为候选列表。
    valid = {tuple(c) for c in codes.tolist()}
    invalid = [(a, b) for a in range(4) for b in range(4) if (a, b) not in valid]
    # 取一个目录中出现过、但确有非法续写的一级前缀。
    prefix = next(a for a, _ in invalid if any(c[0] == a for c in valid))
    allowed = sorted(b for a, b in valid if a == prefix)
    assert 0 < len(allowed) < 4  # 前缀约束确实剪掉了部分二级码
    shared = max(
        sorted(valid),
        key=lambda c: int((codes == torch.tensor(c)).all(-1).sum()),
    )
    candidate_ids = (codes == torch.tensor(shared)).all(-1).nonzero().flatten().tolist()
    assert len(valid) < 24 and len(candidate_ids) > 1  # 存在碰撞：多个物品共用一个码
    print(
        f"recommendation PASS: causality; next-item gradient; "
        f"RQ error {[round(float(e), 2) for e in errors]}; "
        f"{len(valid)} codes for 24 items; {len(invalid)} invalid codes; "
        f"prefix {prefix} allows {allowed}; collision {shared} -> {candidate_ids}"
    )


if __name__ == "__main__":
    main()
