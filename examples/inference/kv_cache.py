"""运行随机初始化的小型 GPT-2，比较逐 token 生成的两条计算路径。"""

import torch
from transformers import GPT2Config, GPT2LMHeadModel


@torch.inference_mode()
def greedy_steps(model, prompt: torch.Tensor, steps: int, *, use_cache: bool):
    sequence = prompt
    past = None
    logits_by_step = []
    input_lengths = []
    for _ in range(steps):
        # 第一次拿到整个提示。缓存已有历史时，后续一步只提交刚生成的位置。
        model_input = sequence if past is None else sequence[:, -1:]
        input_lengths.append(model_input.shape[1])
        output = model(model_input, past_key_values=past, use_cache=use_cache)
        logits = output.logits[:, -1, :]
        logits_by_step.append(logits)
        next_token = logits.argmax(dim=-1, keepdim=True)
        sequence = torch.cat((sequence, next_token), dim=1)
        past = output.past_key_values if use_cache else None
    return sequence, torch.stack(logits_by_step), input_lengths, past


def dense_kv_bytes(*, tokens: int, layers: int, kv_heads: int, head_width: int, bytes_per_element: int) -> int:
    # 单请求的逻辑缓存。每个位置、每层、每个 KV 头同时保存键和值。
    return 2 * tokens * layers * kv_heads * head_width * bytes_per_element


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(7)
    # 本地随机初始化。没有预训练参数，也无需下载 tokenizer。
    model = GPT2LMHeadModel(
        GPT2Config(vocab_size=32, n_positions=16, n_embd=24, n_head=4, n_layer=2)
    ).eval()
    prompt = torch.tensor([[3, 5, 7, 9]])
    full_ids, full_logits, full_lengths, _ = greedy_steps(
        model, prompt, 3, use_cache=False
    )
    cached_ids, cached_logits, cached_lengths, past = greedy_steps(
        model, prompt, 3, use_cache=True
    )

    # 同一输入上比较每步所有词表分数，以及贪心产生的 token。
    torch.testing.assert_close(cached_logits, full_logits, rtol=1e-5, atol=1e-6)
    assert torch.equal(full_ids, cached_ids)
    assert full_lengths == [4, 5, 6] and cached_lengths == [4, 1, 1]
    cached_tokens = past.get_seq_length()
    assert cached_tokens == 6
    size = dense_kv_bytes(tokens=cached_tokens, layers=2, kv_heads=4, head_width=6, bytes_per_element=4)
    assert size == 2304
    print(f"完整前缀 {full_lengths}，带缓存 {cached_lengths}，每步 logits 和输出 token 一致。")
    print(f"末步缓存覆盖 {cached_tokens} 个位置，单请求 K/V 逻辑大小 {size} 字节。")


if __name__ == "__main__":
    main()
