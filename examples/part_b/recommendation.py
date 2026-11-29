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
    # 残差量化：每一级编码前一级尚未表达的部分。
    # 语义码本随机初始化；这里检查流程，不宣称学到了语义。
    vectors = torch.randn(24, 8)
    codebooks = torch.randn(2, 4, 8)
    # 每一级只编码上一级尚未解释的残差。
    residual = vectors.clone()
    codes = []
    for book in codebooks:
        code = torch.cdist(residual, book).argmin(-1)
        codes.append(code)
        residual = residual - book[code]
    codes = torch.stack(codes, 1)
    # 只解码目录中合法的前缀；碰撞映射为候选列表。
    prefix = int(codes[0, 0])
    allowed = sorted(set(codes[codes[:, 0] == prefix, 1].tolist()))
    candidate_ids = (codes == codes[0]).all(-1).nonzero().flatten().tolist()
    assert 0 in candidate_ids and int(codes[0, 1]) in allowed
    print(
        f"recommendation PASS: causality; next-item gradient; valid semantic prefixes; collision candidates={candidate_ids}"
    )


if __name__ == "__main__":
    main()
