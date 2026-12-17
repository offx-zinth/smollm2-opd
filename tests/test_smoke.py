"""CPU smoke tests: tiny random Llama student/teacher (same vocab config) +
real SmolLM2 tokenizer. Verifies: chat formatting + completion masking, data
adapters, math/code verification, one SFT step, one OPD-KL step (chunked,
backward), cross-tokenizer reward scoring, batched generation.

Run:  python tests/test_smoke.py        (needs internet once for the tokenizer files)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.common import load_tokenizer
from src.data_io import read_jsonl, split_prompt_completion
from src.model_utils import encode_example, format_prompt, generate_batch, teacher_completion_mean_logp
from src.prepare_data import (adapt_numina, adapt_open_code_instruct, adapt_open_thoughts,
                              adapt_toolace, adapt_qwen4_traces, parse_qwen_chat_prompt)
from src.train_opd import opd_kl_step, _generate_ids
from src.verify import check_code, check_math


def tiny_model(seed: int, vocab: int):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=128, intermediate_size=256,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=512)
    m = LlamaForCausalLM(cfg)
    m.config.use_cache = False
    return m


def main():
    tok = load_tokenizer("HuggingFaceTB/SmolLM2-360M-Instruct")
    print("tokenizer vocab", len(tok), "eos", tok.eos_token, tok.eos_token_id, "pad", tok.pad_token)

    # --- formatting + masking ---
    recs = read_jsonl(Path(__file__).parent.parent / "data" / "example_traces.jsonl")
    ex = encode_example(tok, recs[0]["messages"], max_len=2048)
    assert ex is not None
    prompt_msgs, completion = split_prompt_completion(recs[0]["messages"])
    prompt_text = format_prompt(tok, prompt_msgs)
    assert "<|im_start|>assistant" in prompt_text and prompt_text.endswith("<|im_start|>assistant\n"), prompt_text
    labels = ex["labels"]
    assert all(l == -100 for l in labels[:ex["prompt_len"]]), "prompt must be masked"
    assert labels[ex["prompt_len"]:] == ex["input_ids"][ex["prompt_len"]:], "completion must be supervised"
    assert ex["input_ids"][-1] == tok.eos_token_id
    print("format/mask OK; prompt_len", ex["prompt_len"], "total", len(ex["input_ids"]))

    # --- adapters (verified schemas) ---
    ot = adapt_open_thoughts({"conversations": [{"from": "human", "value": "q"},
                                                  {"from": "gpt", "value": "a \\boxed{3}"}],
                               "domain": "math", "source": "x", "difficulty": 3})
    assert ot and ot["meta"]["answer"] == "3" and ot["domain"] == "math", ot
    nm = adapt_numina({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a \\boxed{7}"}],
                       "source": "synthetic_math"})
    assert nm and nm["meta"]["answer"] == "7"
    oc = adapt_open_code_instruct({"input": "f?", "output": "def f(): pass", "unit_tests": "assert True",
                                   "tests_execution_status": "passed", "average_test_score": 1.0})
    assert oc and oc["domain"] == "code"
    assert adapt_open_code_instruct({"input": "f?", "output": "x", "tests_execution_status": "failed",
                                     "average_test_score": 1.0}) is None, "failed-exec rows must be dropped"
    ta = adapt_toolace({"system": "tools", "conversations": [{"from": "human", "value": "q"},
                                                              {"from": "gpt", "value": "{}"}]})
    assert ta and ta["messages"][0]["role"] == "system" and ta["domain"] == "agent"
    print("adapters OK")

    # --- Qwen4 v1 adapter (formats observed in real v1 shards) ---
    # chat_think: prompt ends with open <think>, response completes it (code bucket)
    q1 = adapt_qwen4_traces({
        "source": "opencode", "mode": "chat_think", "reasoning_effort": "high", "finish_reason": "stop",
        "total_len": 1286,
        "prompt": "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                  "<|im_start|>user\nPrint sum of primes upto n<|im_end|>\n<|im_start|>assistant\n<think>",
        "response": "Plan...\n```python\nprint(10)\n```</think>## Solution\nDone."})
    assert q1 and q1["domain"] == "code" and q1["messages"][-1]["content"].startswith("<think>Plan..."), q1
    assert q1["meta"]["answer"] is None and q1["meta"]["tests"] == ""  # no trusted gold in v1
    # chat_nothink: prompt ends with empty think pair, response used as-is
    q2 = adapt_qwen4_traces({
        "source": "tulu3_chat", "mode": "chat_nothink", "reasoning_effort": "off", "finish_reason": "stop",
        "total_len": 300,
        "prompt": "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                  "<|im_start|>user\nWrite a poem<|im_end|>\n<|im_start|>assistant\n<think></think>",
        "response": "A poem."})
    assert q2 and q2["messages"][-1]["content"] == "A poem." and q2["domain"] == "reasoning", q2
    # swe_agent: dual system turns merged, trailing <|im_end|> stripped, agent domain
    q3 = adapt_qwen4_traces({
        "source": "swe_agent", "mode": "chat_think", "reasoning_effort": "low", "finish_reason": "stop",
        "total_len": 900,
        "prompt": "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
                  "<|im_start|>system\nYou are a helpful assistant that can interact with a computer.<|im_end|>\n"
                  "<|im_start|>user\nFix the bug<|im_end|>\n<|im_start|>assistant\n<think>",
        "response": "</think>Now view the file:<tool_call>\n<function=str_replace_editor>\n</function>\n</tool_call><|im_end|>"})
    assert q3 and q3["domain"] == "agent", q3
    sys_msgs = [m for m in q3["messages"] if m["role"] == "system"]
    assert len(sys_msgs) == 1 and "Reasoning effort" in sys_msgs[0]["content"] and "interact with a computer" in sys_msgs[0]["content"]
    assert q3["messages"][-1]["content"].startswith("<think></think>Now view") and not q3["messages"][-1]["content"].endswith("<|im_end|>")
    # filters: truncated rollout, raw_completion by default, unparsable prompt
    assert adapt_qwen4_traces({"source": "math_openmath", "mode": "chat_think", "finish_reason": "length",
                                "prompt": "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>",
                                "response": "partial"}) is None
    assert adapt_qwen4_traces({"source": "raw_code", "mode": "raw_completion", "finish_reason": "stop",
                                "prompt": "# Problem\n...", "response": "continuation"}) is None
    raw = adapt_qwen4_traces({"source": "raw_code", "mode": "raw_completion", "finish_reason": "stop",
                               "prompt": "# Problem\n...", "response": "continuation"}, include_raw=True)
    assert raw and raw["domain"] == "code" and raw["messages"][-1]["content"] == "continuation"
    assert adapt_qwen4_traces({"source": "math_openmath", "mode": "chat_think", "finish_reason": "stop",
                                "prompt": "no chat markers", "response": "x"}) is None
    parsed = parse_qwen_chat_prompt("<|im_start|>user\nmulti\n<|im_end|>\n<|im_start|>assistant\nprior<|im_end|>\n"
                                    "<|im_start|>tool\nresult<|im_end|>\n<|im_start|>assistant\n")
    assert parsed and [m["role"] for m in parsed[0]] == ["user", "assistant", "tool"], parsed
    print("qwen4 adapter OK")

    # --- verification ---
    assert check_math("work... \\boxed{6}", "6") and not check_math("\\boxed{5}", "6")
    assert check_code("```python\ndef add(a,b):\n    return a+b\n```", "assert add(2,3)==5")
    assert not check_code("def add(a,b):\n    return a-b", "assert add(2,3)==5")
    print("verify OK")

    # --- tiny student/teacher: SFT step + OPD-KL step ---
    vocab = len(tok)
    student = tiny_model(0, vocab)
    teacher = tiny_model(1, vocab)
    teacher.eval()
    assert student.config.vocab_size == teacher.config.vocab_size == len(tok)

    batch = [encode_example(tok, r["messages"], 2048) for r in recs]
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids = torch.full((len(batch), maxlen), tok.pad_token_id, dtype=torch.long)
    labels = torch.full_like(input_ids, -100)
    attn = torch.zeros_like(input_ids)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        input_ids[i, :n] = torch.tensor(b["input_ids"])
        labels[i, :n] = torch.tensor(b["labels"])
        attn[i, :n] = 1
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
    out = student(input_ids=input_ids, attention_mask=attn, labels=labels)
    print(f"SFT loss step0 = {float(out.loss):.4f}")
    assert torch.isfinite(out.loss)
    opt.zero_grad(); out.loss.backward(); opt.step()

    prompt_ids = []
    for r in recs[:2]:
        pm, _ = split_prompt_completion(r["messages"])
        prompt_ids.append(tok(format_prompt(tok, pm), add_special_tokens=False)["input_ids"])
    seqs = _generate_ids(student, tok, prompt_ids, max_new_tokens=8, temperature=1.0, top_p=0.95)
    prompt_lens = [len(p) for p in prompt_ids]
    for s, pl in zip(seqs, prompt_lens):
        assert s[:pl] == prompt_ids[prompt_lens.index(pl)] if False else len(s) >= pl
    print("generated seq lens", [len(s) for s in seqs], "prompt lens", prompt_lens)
    # prompt prefix must be preserved after left-pad stripping
    assert seqs[0][:prompt_lens[0]] == prompt_ids[0] and seqs[1][:prompt_lens[1]] == prompt_ids[1]

    for p in student.parameters():
        p.grad = None
    kl, mean_len = opd_kl_step(student, teacher, seqs, prompt_lens, tok.pad_token_id,
                               {"kl_direction": "reverse", "kl_temperature": 1.0, "kl_chunk_tokens": 16},
                               torch.device("cpu"), torch.bfloat16, scaler=None)
    grad_ok = any(p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0
                  for p in student.parameters())
    assert kl >= 0 and grad_ok, f"KL={kl} grad_ok={grad_ok}"
    opt.zero_grad(); opt.step()
    print(f"OPD-KL step OK: kl={kl:.4f} mean_completion_tokens={mean_len:.0f}")

    # --- batched generation + cross scoring ---
    outs = generate_batch(student, tok, [format_prompt(tok, [{"role": "user", "content": "hi"}])],
                          max_new_tokens=5, temperature=0.0)
    assert len(outs) == 1
    score = teacher_completion_mean_logp(teacher, tok, "prompt", "some completion text", torch.device("cpu"))
    assert score == score and abs(score) < 1e6  # finite (could be -inf only for empty completion)
    print("generate + teacher-score OK, score=", score)
    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
