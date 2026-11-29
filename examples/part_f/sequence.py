"""显式错位、忽略 padding、按有效 token 归约与码长单位。"""

import math
import torch
from torch.nn import functional as F


def main():
    torch.manual_seed(7)
    logits = torch.randn(2, 4, 5, requires_grad=True)
    ids = torch.tensor([[1, 2, 3, 4, 2], [1, 3, 0, 0, 0]])
    target = ids[:, 1:].clone()
    target[target == 0] = -100
    valid = target != -100
    # 手写接口在外面移位；logits 已与四个下一 token 标签对应。
    loss = F.cross_entropy(
        logits.flatten(0, 1), target.flatten(), ignore_index=-100
    )
    safe = target.clamp_min(0)
    token_nll = -logits.log_softmax(-1).gather(-1, safe[..., None]).squeeze(-1)
    torch.testing.assert_close(loss, token_nll[valid].mean())
    loss.backward()
    assert logits.grad[~valid].abs().sum() == 0
    # 同样数据与分词器下，perplexity=exp(平均 token NLL)。
    perplexity = loss.detach().exp()
    assert perplexity >= 1
    # 假设这批被监督内容有 12 个原始字节；仅演示单位换算。
    bits_per_byte = token_nll.detach()[valid].sum() / (12 * math.log(2))
    assert bits_per_byte > 0
    print(
        "sequence PASS: shifted targets; valid-token mean; zero padding gradients; nats/bits units"
    )


if __name__ == "__main__":
    main()
