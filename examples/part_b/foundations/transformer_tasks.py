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
    logits = nn.Linear(12, 8)(encoder(embedding(masked)))
    nn.functional.cross_entropy(logits[selected], ids[selected]).backward()
    assert embedding.weight.grad.abs().sum() > 0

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
    print(
        "transformer_tasks PASS: selected-token MLM loss; encoder-decoder target causality"
    )


if __name__ == "__main__":
    main()
