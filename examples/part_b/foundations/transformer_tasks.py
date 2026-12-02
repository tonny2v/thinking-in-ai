"""对比双向掩码建模和 encoder-decoder 的因果目标。"""

import torch
from torch import nn


def main():
    torch.manual_seed(7)
    embedding = nn.Embedding(8, 12)
    # 双向编码器能看两侧，但损失只监督人工遮挡的位置。
    layer = nn.TransformerEncoderLayer(12, 3, 24, dropout=0.0, batch_first=True)
    encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
    ids = torch.tensor([[1, 2, 3, 4], [1, 3, 4, 2]])
    selected = torch.tensor(
        [[False, True, False, False], [False, False, True, False]]
    )
    masked = ids.clone()
    masked[selected] = 7
    head = nn.Linear(12, 8)
    logits = head(encoder(embedding(masked)))
    logits.retain_grad()
    nn.functional.cross_entropy(logits[selected], ids[selected]).backward()
    # 只有被选择的位置收到损失梯度；其余位置的 logits 梯度严格为 0。
    assert logits.grad[~selected].abs().max() == 0
    assert (logits.grad[selected].abs().sum(-1) > 0).all()
    # 双向可见：只改遮挡位置右侧的 token，遮挡位置的预测也随之改变。
    with torch.no_grad():
        right = masked.clone()
        right[0, 3] = 5
        moved = head(encoder(embedding(right)))[0, 1] - logits[0, 1]
    assert moved.abs().max() > 1e-4

    # 条件生成另有源序列；目标端仍需因果掩码。
    model = nn.Transformer(
        d_model=12,
        nhead=3,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=24,
        dropout=0.0,
        batch_first=True,
    ).eval()
    source, target = torch.randn(2, 4, 12), torch.randn(2, 3, 12)
    blocked = torch.ones(3, 3, dtype=torch.bool).triu(1)
    baseline = model(source, target, tgt_mask=blocked)
    changed = target.clone()
    changed[:, 2:] += 100
    torch.testing.assert_close(
        baseline[:, :2], model(source, changed, tgt_mask=blocked)[:, :2]
    )
    # 反例：去掉 tgt_mask，未来目标会泄漏到早期输出。
    leaked = model(source, changed)[:, :2] - model(source, target)[:, :2]
    assert leaked.abs().max() > 1e-3
    print(
        "transformer_tasks PASS: selected-token MLM loss; encoder-decoder target causality"
    )


if __name__ == "__main__":
    main()
