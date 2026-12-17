"""Chat formatting, tokenization with completion-only targets, batched generation,
and sequence log-prob scoring. Pure torch/transformers - no TRL dependency, so this
keeps working across transformers major versions on Kaggle.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .data_io import split_prompt_completion


def format_prompt(tokenizer, messages: list[dict]) -> str:
    """Render prompt messages with the tokenizer's chat template (SmolLM2: ChatML
    <|im_start|>role ... <|im_end|>). Falls back to manual ChatML if no template."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    out = ""
    if not messages or messages[0].get("role") != "system":
        out += "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n"
        msgs = messages
    else:
        msgs = messages
    for m in msgs:
        out += f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n"
    out += "<|im_start|>assistant\n"
    return out


def encode_example(tokenizer, messages: list[dict], max_len: int) -> dict | None:
    """Prompt+completion token ids with labels masked on the prompt (completion-only loss).
    Returns None if the example exceeds max_len (caller filters/counts)."""
    prompt_msgs, completion = split_prompt_completion(messages)
    prompt_text = format_prompt(tokenizer, prompt_msgs)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    eos_id = tokenizer.eos_token_id
    if eos_id is not None:
        completion_ids = completion_ids + [eos_id]
    input_ids = prompt_ids + completion_ids
    if len(input_ids) > max_len:
        return None
    labels = [-100] * len(prompt_ids) + completion_ids[:]
    return {"input_ids": input_ids, "labels": labels, "prompt_len": len(prompt_ids)}


def encode_prompt(tokenizer, messages: list[dict], max_len: int) -> dict | None:
    ids = tokenizer(format_prompt(tokenizer, messages), add_special_tokens=False)["input_ids"]
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "prompt_len": len(ids)}


def collate(batch: list[dict], pad_id: int, device: torch.device) -> dict:
    """Right-pad a batch of encoded examples. Returns tensors on `device`."""
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        ids, lab = b["input_ids"], b["labels"]
        pad = maxlen - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(lab + [-100] * pad)
        attn.append([1] * len(ids) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attn, dtype=torch.long, device=device),
        "prompt_lens": [b.get("prompt_len", 0) for b in batch],
    }


@torch.no_grad()
def generate_batch(model, tokenizer, prompt_texts: list[str], max_new_tokens: int,
                     temperature: float = 1.0, top_p: float = 0.95,
                     num_return_sequences: int = 1, device: torch.device | None = None) -> list[list[str]]:
    """Batched sampling. Returns completions[len(prompt_texts)][num_return_sequences].

    Left-pads prompts (required for decoder-only generation), sets pad=eos like SmolLM2.
    """
    device = device or next(model.parameters()).device
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    enc = tokenizer(prompt_texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                      pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    if temperature > 0:
        gen_kwargs.update(temperature=max(temperature, 1e-4), top_p=top_p)
    if num_return_sequences > 1:
        gen_kwargs["num_return_sequences"] = num_return_sequences
    was_training = model.training
    model.eval()
    try:
        out = model.generate(**enc, **gen_kwargs)
    finally:
        tokenizer.padding_side = old_side
        if was_training:
            model.train()
    plen = enc["input_ids"].shape[1]
    completions = []
    for i in range(len(prompt_texts)):
        row = []
        for j in range(num_return_sequences):
            ids = out[i * num_return_sequences + j, plen:]
            row.append(tokenizer.decode(ids, skip_special_tokens=True))
        completions.append(row)
    return completions


def completion_logprob_sum(model, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                           prompt_lens: list[int]) -> torch.Tensor:
    """Sum of log p(completion tokens) per sequence (differentiable w.r.t. model).
    input_ids/attention_mask: [B, T] right-padded. Returns [B] tensor."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    return _logprob_sum_from_logits(logits, input_ids, attention_mask, prompt_lens)


def _logprob_sum_from_logits(logits, input_ids, attention_mask, prompt_lens):
    # logits at position t predict token t+1
    logp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    tgt = input_ids[:, 1:]
    tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    total = tok_lp.new_zeros(tok_lp.shape[0])
    for i, plen in enumerate(prompt_lens):
        # completion token positions in tgt-indexing: plen-1 .. len-2 ; restricted to real tokens
        end = int(attention_mask[i].sum().item()) - 1
        if end > plen - 1:
            total = total.clone()
            total[i] = tok_lp[i, plen - 1:end].sum()
    return total


@torch.no_grad()
def teacher_completion_mean_logp(teacher, teacher_tok, prompt_text: str, completion_text: str,
                                 device: torch.device) -> float:
    """Mean logprob of `completion_text` under the teacher, tokenized by the TEACHER's
    tokenizer (works cross-tokenizer: SmolLM2 student, Qwen teacher, etc.).
    Prompt length measured in teacher tokens of the prompt rendered standalone;
    boundary effects are negligible for a mean over a full completion."""
    p_ids = teacher_tok(prompt_text, add_special_tokens=False)["input_ids"]
    c_ids = teacher_tok(completion_text, add_special_tokens=False)["input_ids"][:512]
    if not c_ids:
        return float("-inf")
    ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
    logits = teacher(input_ids=ids).logits[0].float()
    logp = F.log_softmax(logits, dim=-1)
    tgt = ids[0, 1:]
    tok_lp = logp[:-1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return float(tok_lp[len(p_ids) - 1:].mean().item()) if len(p_ids) >= 1 else float(tok_lp.mean().item())
