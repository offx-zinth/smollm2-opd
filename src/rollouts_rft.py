"""Stage 2 alternative / Stage 3 - Rejection Sampling Fine-Tuning (RFT / STaR).

The SFT student samples k completions per prompt (on-policy), only verified-correct
traces are kept (math: exact final answer; code: passing unit tests executed in a
subprocess sandbox), and train_sft.py is re-run on those self-generated traces.
No teacher model needed - the verifier is the teacher. Particularly effective for
a 360M student, whose own correct solutions are in-distribution and learnable,
unlike very long frontier traces.

Loop:  train_sft (frontier) -> rollouts_rft -> train_sft on rft_traces -> repeat 1-2x.

Multi-GPU (later stage): run under torchrun --nproc_per_node=2 to use both T4s -
prompts are sharded by rank, each rank generates/verifies its shard on its own GPU
and writes a partial file; rank 0 merges after a barrier. Single-GPU unchanged.
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.distributed as dist

from src.common import load_causal_lm, load_config, load_tokenizer, resolve, set_seed
from src.data_io import read_jsonl, write_jsonl
from src.model_utils import format_prompt, generate_batch
from src.verify import verify_completion


def main(config_path: str | None = None, model_path: str | None = None,
         prompts_jsonl: str | None = None, output_jsonl: str | None = None,
         max_prompts: int | None = None):
    cfg = load_config(config_path)
    rcfg = cfg.get("rft") or {}
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_dist = world_size > 1
    set_seed(cfg.get("runtime", {}).get("seed", 17) + rank)
    rng = random.Random(cfg.get("runtime", {}).get("seed", 17) + 7)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank if is_dist else 0)
    device = torch.device(f"cuda:{local_rank}") if (is_dist and torch.cuda.is_available()) else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    if is_dist:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo",
                                rank=rank, world_size=world_size)
    def log(msg):
        if rank == 0:
            print(msg, flush=True)

    model_name = model_path or cfg["model"].get("student_init") or cfg["model"]["base"]
    tok = load_tokenizer(cfg["model"]["base"])  # tokenizer = student's chat format
    model = load_causal_lm(model_name, dtype=torch.float16 if device.type == "cuda" else torch.float32, device=device,
                           attn_implementation=cfg["model"].get("attn_implementation"))
    model.eval()

    prompts = read_jsonl(resolve(prompts_jsonl or cfg["data"]["prompts_jsonl"]))
    prompts = [p for p in prompts if p.get("verify")]  # only verifiable prompts yield training signal
    rng.shuffle(prompts)
    if max_prompts:
        prompts = prompts[:max_prompts]
    total_prompts = len(prompts)
    if is_dist:
        prompts = prompts[rank::world_size]
    log(f"[rft] {total_prompts} verifiable prompts ({len(prompts)} on rank {rank}/{world_size}), model={model_name}")

    k = int(rcfg.get("samples_per_prompt", 4))
    batch = 8
    kept: list[dict] = []
    solved = 0
    for start in range(0, len(prompts), batch):
        chunk = prompts[start:start + batch]
        texts = [format_prompt(tok, p["messages"]) for p in chunk]
        completions = generate_batch(model, tok, texts, int(rcfg.get("max_new_tokens", 512)),
                                     temperature=float(rcfg.get("temperature", 1.0)),
                                     top_p=float(rcfg.get("top_p", 0.95)),
                                     num_return_sequences=k, device=device)
        for rec, comps in zip(chunk, completions):
            good = [c for c in comps if verify_completion(c, rec["verify"],
                    code_timeout_s=int(rcfg.get("code_timeout_s", 5))) > 0]
            if good:
                solved += 1
                kept.append({"messages": list(rec["messages"]) + [{"role": "assistant", "content": good[0]}],
                             "source": "rft_self_generated", "domain": rec.get("domain"),
                             "meta": {"verify": rec["verify"], "n_correct_of_k": f"{len(good)}/{k}"}})
        log(f"[rft] rank{rank}: {min(start+batch, len(prompts))}/{len(prompts)} prompts, "
            f"solved={solved}, kept_traces={len(kept)}")

    out = Path(output_jsonl or rcfg.get("output_jsonl", "data/rft_traces.jsonl"))
    if not out.is_absolute() and out.parts and out.parts[0] == "data":
        out = resolve(out)
    if is_dist:
        partial = out.with_suffix(f".rank{rank}.jsonl")
        write_jsonl(kept, partial)
        dist.barrier()
        if rank == 0:
            merged: list[dict] = []
            for r in range(world_size):
                merged += read_jsonl(out.with_suffix(f".rank{r}.jsonl"))
            write_jsonl(merged, out)
            log(f"[rft] merged {len(merged)} traces from {world_size} ranks -> {out}")
            log(f"[rft] next: torchrun --standalone --nproc_per_node=2 train.py sft --train-jsonl {out} --base-model {model_name}")
        dist.destroy_process_group()
        return
    write_jsonl(kept, out)
    print(f"[rft] pass@k={solved/max(1,len(prompts)):.2%} on verifiable prompts; wrote {len(kept)} traces -> {out}")
    print(f"[rft] next: python train.py sft --train-jsonl {out} --base-model {model_name}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None, help="student checkpoint (default: model.student_init / base)")
    ap.add_argument("--prompts-jsonl", default=None)
    ap.add_argument("--output-jsonl", default=None)
    ap.add_argument("--max-prompts", type=int, default=None)
    a = ap.parse_args()
    main(a.config, a.model, a.prompts_jsonl, a.output_jsonl, a.max_prompts)
