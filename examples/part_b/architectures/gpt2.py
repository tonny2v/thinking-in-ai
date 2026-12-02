"""用真实 Transformers GPT-2 小配置核对因果语言模型接口。"""

import torch
from torch.nn import functional as F
from transformers import GPT2Config, GPT2LMHeadModel


def main():
    torch.manual_seed(7)
    # 从配置随机初始化；不加载分词器、数据或预训练检查点。
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=32, n_positions=16, n_embd=24, n_head=4, n_layer=2
        )
    ).eval()
    # GPT2LMHeadModel 的类名不含 ForCausalLM；不显式指定时库会打印警告并回退到同一个损失。
    model.loss_type = "ForCausalLM"
    tokens = torch.tensor([[3, 5, 7, 9, 11, 13]])
    assert model.transformer.wte.weight is model.lm_head.weight

    # labels 与输入同形。库内部对齐 t 的预测与 t+1 的标签。
    output = model(tokens, labels=tokens, use_cache=False)
    manual_loss = F.cross_entropy(output.logits[0, :-1], tokens[0, 1:])
    torch.testing.assert_close(output.loss, manual_loss)
    output.loss.backward()
    assert model.transformer.wpe.weight.grad.abs().sum() > 0

    with torch.no_grad():
        # 改未来 token，前四个位置的预测不变。
        changed = tokens.clone()
        changed[:, 4:] = torch.tensor([12, 14])
        torch.testing.assert_close(
            model(changed, use_cache=False).logits[:, :4], output.logits[:, :4]
        )

        # 一次前向缓存前四个位置，再送入两个新编号，位置应从 4 接续。
        prefix = model(tokens[:, :4], use_cache=True)
        continuation = model(
            tokens[:, 4:],
            past_key_values=prefix.past_key_values,
            use_cache=True,
        )
        torch.testing.assert_close(
            continuation.logits, output.logits[:, 4:], atol=1e-6, rtol=1e-5
        )
        # 反例：续算会就地追加缓存，故重新缓存前缀；把新编号错标为位置 0、1，预测应改变。
        wrong = model(
            tokens[:, 4:],
            past_key_values=model(tokens[:, :4], use_cache=True).past_key_values,
            position_ids=torch.tensor([[0, 1]]),
            use_cache=True,
        )
        assert not torch.allclose(wrong.logits, output.logits[:, 4:], atol=1e-3)
    print("gpt2 PASS: tied embeddings, shifted CE, causality and cache offsets")


if __name__ == "__main__":
    main()
