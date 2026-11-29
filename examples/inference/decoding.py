"""用同一组 logits 对照贪心、温度和 top-p 的采样范围。"""

import torch


def nucleus_distribution(logits: torch.Tensor, *, temperature: float, top_p: float):
    # 只传单条请求、最后一个位置的一维词表分数。
    if logits.ndim != 1 or logits.numel() == 0:
        raise ValueError("请传入单条请求的一维非空词表分数")
    if not temperature > 0 or not 0 < top_p <= 1:
        raise ValueError("温度须为正数，top_p 须在 (0, 1] 内")
    # 先排序，再保留达到概率质量门槛所需的最短前缀。
    probabilities = (logits / temperature).softmax(dim=-1)
    values, token_ids = probabilities.sort(descending=True)
    before = values.cumsum(dim=-1) - values
    keep = before < top_p
    retained = values[keep]
    return token_ids[keep], retained / retained.sum()


def main() -> None:
    logits = torch.tensor([2.0, 1.0, 0.0])
    baseline = logits.softmax(dim=-1)
    cooled = (logits / 0.5).softmax(dim=-1)
    assert logits.argmax().item() == 0 and cooled[0] > baseline[0]
    print("温度 1 和 0.5 时，第一项概率", round(baseline[0].item(), 3), round(cooled[0].item(), 3))

    token_ids, p = nucleus_distribution(logits, temperature=1, top_p=0.8)
    assert token_ids.tolist() == [0, 1]
    torch.testing.assert_close(p, torch.tensor([2.0, 1.0]).softmax(dim=-1))
    torch.testing.assert_close(p.sum(), torch.tensor(1.0))
    print("top-p=0.8 保留编号", token_ids.tolist(), "归一化后", [round(x, 3) for x in p.tolist()])


if __name__ == "__main__":
    main()
