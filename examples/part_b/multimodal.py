"""随机 CLIP 与按类型选择的 FFN；检查计算路径，不评测预训练能力。"""

import torch
from torch import nn
from transformers import CLIPConfig, CLIPModel


class TypeRoutedBlock(nn.Module):
    def __init__(self, width=32):
        """定义本模型使用的参数与子模块；输入输出约定见 forward。"""
        super().__init__()
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(width, 64), nn.GELU(), nn.Linear(64, width)
                )
                for _ in range(2)
            ]
        )

    def forward(self, x, types):
        """共享注意力先交换信息，再按给定类型选择各自的 FFN。"""
        h, _ = self.attention(x, x, x, need_weights=False)
        h = x + h
        out = h.clone()
        for kind, expert in enumerate(self.experts):
            mask = types == kind
            out[mask] = out[mask] + expert(h[mask])
        return out


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    torch.manual_seed(7)
    model = CLIPModel(
        CLIPConfig(
            projection_dim=16,
            text_config=dict(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                max_position_embeddings=16,
                bos_token_id=1,
                # 避开 2：Transformers 对 eos_token_id == 2 保留旧检查点的 argmax 池化。
                eos_token_id=3,
                pad_token_id=0,
            ),
            vision_config=dict(
                image_size=32,
                patch_size=8,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
            ),
        )
    ).eval()
    # 真实 CLIP 结构使用随机小配置，匹配分数不具备真实语义。
    ids = torch.tensor([[1, 4, 5, 3], [1, 8, 9, 3]])
    pixels = torch.randn(2, 3, 32, 32)
    out = model(input_ids=ids, pixel_values=pixels, return_loss=True)
    torch.testing.assert_close(out.logits_per_image, out.logits_per_text.T)
    # 文本塔取 EOS 位置（本例为最后一个 token）的隐状态作为句向量。
    text = out.text_model_output
    torch.testing.assert_close(text.pooler_output, text.last_hidden_state[:, -1])
    out.loss.backward()
    assert model.visual_projection.weight.grad.abs().sum() > 0
    # 改文字不改变图像编码，验证双塔在前向时相互独立。
    with torch.no_grad():
        changed = model(input_ids=ids.flip(0), pixel_values=pixels)
        torch.testing.assert_close(out.image_embeds, changed.image_embeds)
        # 相似度矩阵的列随文字顺序一起交换。
        torch.testing.assert_close(changed.logits_per_image, out.logits_per_image.flip(-1))
    # 类型事先给定；这不是按内容打分的 top-k 路由。
    routed = TypeRoutedBlock()
    x = torch.randn(2, 6, 32)
    types = torch.tensor([[0, 0, 0, 1, 1, 1]]).expand(2, -1)
    result = routed(x, types)
    result.square().mean().backward()
    assert all(e[0].weight.grad.abs().sum() > 0 for e in routed.experts)
    print(
        "multimodal PASS: contrastive loss; independent CLIP encoders; gradients in both type-routed experts"
    )


if __name__ == "__main__":
    main()
