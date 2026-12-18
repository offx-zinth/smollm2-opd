"""Quick evaluations: GSM8K accuracy (final-answer extraction) + MBPP pass rate (exec).
Both datasets are small; subset sizes in config.eval. Report pass@1 with temp=0 generation.
Note SmolLM2-360M is a tiny model - use this for relative comparisons between your
checkpoints (base vs SFT vs OPD), not as an absolute capability claim.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.common import load_causal_lm, load_config, load_tokenizer, pick_device
from src.model_utils import format_prompt, generate_batch
from src.verify import check_code, check_math

MATH_SYS = "You are a helpful AI assistant. Solve the problem step by step, then give the final answer in \\boxed{}."
CODE_SYS = "You are a helpful AI assistant. Write Python code that solves the problem. Put the code in a ```python block."


def _load_gsm8k(n: int):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    out = []
    for row in list(ds)[:n]:
        ans = row["answer"].split("####")[-1].strip()
        out.append((row["question"], ans))
    return out


def _load_mbpp(n: int):
    from datasets import load_dataset
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    out = []
    for row in list(ds)[:n]:
        tests = "\n".join(row.get("test_list") or [])
        text = row.get("text") or row.get("prompt") or ""
        if text and tests:
            out.append((text, tests))
    return out


def main(config_path: str | None = None, model_path: str | None = None, skip_code: bool = False):
    cfg = load_config(config_path)
    ecfg = cfg.get("eval") or {}
    device = pick_device()
    tok = load_tokenizer(cfg["model"]["base"])
    model_name = model_path or cfg["model"].get("student_init") or cfg["model"]["base"]
    model = load_causal_lm(model_name, dtype=torch.float16 if device.type == "cuda" else torch.float32,
                           device=device, attn_implementation=cfg["model"].get("attn_implementation"))
    model.eval()
    max_new = int(ecfg.get("max_new_tokens", 512))
    results = {"model": model_name}

    try:
        gsm = _load_gsm8k(int(ecfg.get("gsm8k_n", 200)))
        prompts = [format_prompt(tok, [{"role": "system", "content": MATH_SYS},
                                       {"role": "user", "content": q}]) for q, _ in gsm]
        correct = 0
        for s in range(0, len(prompts), 16):
            outs = generate_batch(model, tok, prompts[s:s + 16], max_new, temperature=0.0, device=device)
            for (_, gold), comp in zip(gsm[s:s + 16], outs):
                correct += int(check_math(comp[0], gold))
        results["gsm8k_acc"] = correct / max(1, len(gsm))
        print(f"[eval] GSM8K acc={results['gsm8k_acc']:.3f} ({correct}/{len(gsm)})")
    except Exception as e:
        print(f"[eval] GSM8K skipped: {e}")

    if not skip_code:
        try:
            mbpp = _load_mbpp(int(ecfg.get("mbpp_n", 100)))
            prompts = [format_prompt(tok, [{"role": "system", "content": CODE_SYS},
                                           {"role": "user", "content": q}]) for q, _ in mbpp]
            passed = 0
            for s in range(0, len(prompts), 16):
                outs = generate_batch(model, tok, prompts[s:s + 16], max_new, temperature=0.0, device=device)
                for (_, tests), comp in zip(mbpp[s:s + 16], outs):
                    passed += int(check_code(comp[0], tests, timeout_s=10))
            results["mbpp_pass1"] = passed / max(1, len(mbpp))
            print(f"[eval] MBPP pass@1={results['mbpp_pass1']:.3f} ({passed}/{len(mbpp)})")
        except Exception as e:
            print(f"[eval] MBPP skipped: {e}")

    print("[eval]", results)
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--skip-code", action="store_true")
    a = ap.parse_args()
    main(a.config, a.model, a.skip_code)
