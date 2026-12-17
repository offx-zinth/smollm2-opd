"""Stage 1 - SFT on frontier traces (off-policy distillation).

Full fine-tune (default) of SmolLM2-360M with completion-only loss: prompt tokens are
label-masked so the model learns to produce reasoning/code/tool-call traces, not to
model the prompts. Manual loop (no TRL/Trainer) for version robustness on Kaggle.

Multi-GPU: run under torchrun for both Kaggle T4s at once, e.g.
  torchrun --standalone --nproc_per_node=2 train.py sft
Auto-detected from torchrun env vars (RANK/WORLD_SIZE/LOCAL_RANK); single-GPU/CPU
invocation (`python train.py sft`) is unchanged. Speed measures enabled by default:
length-grouped batches (minimal padding on variable-length traces), batched fast
tokenization, fused AdamW, pinned-memory loaders. With 2xT4 use per_device_batch=8,
grad_accum=1 (effective batch 16).
"""
from __future__ import annotations

import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.common import (amp_dtype, load_causal_lm, load_config, load_tokenizer,
                        maybe_lora, resolve, save_model_and_tokenizer, set_seed, working_dir)
from src.data_io import read_jsonl, split_prompt_completion
from src.model_utils import format_prompt


def distributed_info() -> tuple[int, int, int]:
    """(rank, world_size, local_rank) from torchrun env; (0,1,0) if not launched via torchrun."""
    return (int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)),
            int(os.environ.get("LOCAL_RANK", 0)))


class TraceDataset(Dataset):
    def __init__(self, rows, tokenizer, max_len):
        # Batched fast-tokenizer encoding (one pass over all texts) instead of per-row calls.
        self.examples, self.skipped = [], 0
        prompt_texts, completions = [], []
        valid_rows = []
        for r in rows:
            try:
                prompt_msgs, completion = split_prompt_completion(r["messages"])
            except Exception:
                self.skipped += 1
                continue
            prompt_texts.append(format_prompt(tokenizer, prompt_msgs))
            completions.append(completion)
            valid_rows.append(r)
        if not prompt_texts:
            return
        prompt_enc = tokenizer(prompt_texts, add_special_tokens=False)["input_ids"]
        comp_enc = tokenizer(completions, add_special_tokens=False)["input_ids"]
        eos_id = tokenizer.eos_token_id
        for p_ids, c_ids in zip(prompt_enc, comp_enc):
            c_ids = c_ids + ([eos_id] if eos_id is not None else [])
            input_ids = p_ids + c_ids
            if len(input_ids) > max_len:
                self.skipped += 1
                continue
            labels = [-100] * len(p_ids) + c_ids[:]
            self.examples.append({"input_ids": input_ids, "labels": labels, "prompt_len": len(p_ids)})
        self.lengths = [len(e["input_ids"]) for e in self.examples]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


class LengthGroupedBatchSampler:
    """Token-budget batches of similar-length sequences (minimal padding waste).

    Sequences sorted by length and packed greedily: a batch holds up to `max_batch`
    sequences while (count x max_len_in_batch) <= `max_tokens`, so short traces get
    large batches and long traces small ones at a constant activation-memory ceiling.
    Step order shuffled per epoch. With world_size>1, global batches are
    stride-assigned to ranks and trimmed to an equal per-rank count so DDP ranks
    execute the same number of steps.
    """

    def __init__(self, lengths, max_batch=32, max_tokens=16384, seed=17, world_size=1, rank=0):
        self.lengths = lengths
        self.max_batch = max_batch
        self.max_tokens = max_tokens
        self.seed = seed
        self.world_size = world_size
        self.rank = rank
        self.epoch = 0
        self._n_batches = self._count_batches()

    def _make_batches(self, order):
        batches, cur = [], []
        for idx in order:
            if cur and (len(cur) >= self.max_batch or
                        (len(cur) + 1) * self.lengths[cur[0]] > self.max_tokens):
                batches.append(cur)
                cur = []
            cur.append(idx)
        if cur:
            batches.append(cur)
        return batches

    def _count_batches(self):
        order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i], reverse=True)
        return len(self._make_batches(order))

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 10007)
        self.epoch += 1
        order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i], reverse=True)
        batches = self._make_batches(order)
        rng.shuffle(batches)
        if self.world_size > 1:
            if len(batches) < self.world_size:
                # tiny dataset edge: every rank runs every batch (identical grads
                # allreduce consistently; step counts stay equal)
                return iter(batches)
            mine = batches[self.rank::self.world_size]
            # equalize: every rank must run the same number of steps
            counts = [len(batches[r::self.world_size]) for r in range(self.world_size)]
            mine = mine[:min(counts)]
            return iter(mine)
        return iter(batches)

    def __len__(self):
        n_batches = self._n_batches
        if self.world_size > 1 and n_batches >= self.world_size:
            return min(len([b for b in range(n_batches) if b % self.world_size == r])
                       for r in range(self.world_size))
        return n_batches


def train_one_epoch(model, loader, pad_id, opt, sched, scaler, device, autocast_dtype, accum, cfg_sft, epoch, rank=0):
    model.train()
    total_loss, steps = 0.0, 0
    micro = 0
    pbar = tqdm(loader, desc=f"epoch {epoch}", leave=False, disable=rank != 0)
    for batch_raw in pbar:
        maxlen = max(len(b["input_ids"]) for b in batch_raw)
        input_ids = torch.full((len(batch_raw), maxlen), pad_id, dtype=torch.long)
        labels = torch.full((len(batch_raw), maxlen), -100, dtype=torch.long)
        attn = torch.zeros((len(batch_raw), maxlen), dtype=torch.long)
        for i, b in enumerate(batch_raw):
            n = len(b["input_ids"])
            input_ids[i, :n] = torch.tensor(b["input_ids"])
            labels[i, :n] = torch.tensor(b["labels"])
            attn[i, :n] = 1
        input_ids, labels, attn = input_ids.to(device), labels.to(device), attn.to(device)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=device.type == "cuda"):
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            loss = out.loss / accum
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        total_loss += float(out.loss.detach())
        steps += 1
        micro += 1
        if micro == accum:
            if scaler is not None:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler is not None:
                scaler.step(opt); scaler.update()
            else:
                opt.step()
            sched.step(); opt.zero_grad(set_to_none=True)
            micro = 0
            pbar.set_postfix(loss=f"{total_loss / max(steps,1):.4f}")
    if micro > 0:  # tail step
        if scaler is not None:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler is not None:
            scaler.step(opt); scaler.update()
        else:
            opt.step()
        sched.step(); opt.zero_grad(set_to_none=True)
    return total_loss / max(steps, 1)


def main(config_path: str | None = None, train_jsonl: str | None = None, output_dir: str | None = None,
         base_model: str | None = None, epochs: int | None = None, lr: float | None = None):
    cfg = load_config(config_path)
    scfg = dict(cfg.get("sft") or {})
    if output_dir: scfg["output_dir"] = output_dir
    if epochs is not None: scfg["epochs"] = epochs
    if lr is not None: scfg["lr"] = lr
    rank, world_size, local_rank = distributed_info()
    is_ddp = world_size > 1
    set_seed(cfg.get("runtime", {}).get("seed", 17) + rank)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank if is_ddp else 0)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device(f"cuda:{local_rank}") if (is_ddp and torch.cuda.is_available()) else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    if is_ddp:
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    def log(msg):
        if rank == 0:
            print(msg, flush=True)
    autocast_dtype, needs_scaler = amp_dtype(device, precision=str(scfg.get("precision", "auto")))
    log(f"[sft] device={device} autocast={autocast_dtype} scaler={needs_scaler} world_size={world_size} "
        f"precision={scfg.get('precision', 'auto')}")

    tok = load_tokenizer(base_model or cfg["model"]["base"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    train_path = resolve(train_jsonl or cfg["data"]["train_jsonl"])
    rows = read_jsonl(train_path)
    ds = TraceDataset(rows, tok, cfg["data"].get("max_len", cfg["model"].get("max_len", 2048)))
    log(f"[sft] examples={len(ds)} skipped_too_long_or_invalid={ds.skipped} from {train_path}")
    if len(ds) == 0:
        raise RuntimeError("no usable examples after length filter - check train_jsonl / max_len")

    batch_sampler = LengthGroupedBatchSampler(ds.lengths, max_batch=int(scfg.get("per_device_batch", 32)),
                                              max_tokens=int(scfg.get("max_batch_tokens", 16384)),
                                              seed=cfg.get("runtime", {}).get("seed", 17),
                                              world_size=world_size, rank=rank)
    loader = DataLoader(ds, batch_sampler=batch_sampler,
                        num_workers=cfg.get("runtime", {}).get("num_workers", 2), drop_last=False,
                        collate_fn=lambda b: b,  # variable-length token lists; padded in train_one_epoch
                        pin_memory=device.type == "cuda",
                        persistent_workers=cfg.get("runtime", {}).get("num_workers", 2) > 0)

    init = base_model or cfg["model"].get("student_init") or cfg["model"]["base"]
    # Load weights fp32 for stable AdamW under fp16 autocast on T4/P100; bf16 base weights
    # would silently lose small updates. 360M fp32+AdamW ~6GB - fits Kaggle 15GB easily.
    model = load_causal_lm(init, dtype=torch.float32, device=device,
                           attn_implementation=cfg["model"].get("attn_implementation"))
    if scfg.get("lora"):
        model = maybe_lora(model, scfg.get("lora_r", 32), scfg.get("lora_alpha", 64))
    model.config.use_cache = False
    if scfg.get("gradient_checkpointing"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if is_ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None,
                    find_unused_parameters=False)

    accum = int(scfg.get("grad_accum", 1))
    total_steps = max(1, (len(loader) // accum) * int(scfg.get("epochs", 1)))
    log(f"[sft] token-budget batches (<= {scfg.get('max_batch_tokens', 16384)} tok, cap {scfg.get('per_device_batch', 32)}/GPU) "
        f"steps/epoch={len(loader) // accum} total_opt_steps={total_steps}")
    try:
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                lr=float(scfg.get("lr", 1e-5)), fused=device.type == "cuda",
                                weight_decay=float(scfg.get("weight_decay", 0.0)), betas=(0.9, 0.999))
    except TypeError:
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                lr=float(scfg.get("lr", 1e-5)),
                                weight_decay=float(scfg.get("weight_decay", 0.0)), betas=(0.9, 0.999))
    warmup = max(1, int(total_steps * float(scfg.get("warmup_ratio", 0.03))))
    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=needs_scaler) if device.type == "cuda" else None

    out_root = Path(scfg["output_dir"])
    if not out_root.is_absolute() and (working_dir() != Path.cwd()):
        out_root = working_dir() / out_root.name if str(out_root).startswith("outputs") else out_root

    t0 = time.time()
    raw_model = model.module if is_ddp else model
    for epoch in range(1, int(scfg.get("epochs", 1)) + 1):
        avg = train_one_epoch(model, loader, pad_id, opt, sched, scaler, device, autocast_dtype,
                              accum, scfg, epoch, rank=rank)
        log(f"[sft] epoch {epoch} done loss={avg:.4f} elapsed={time.time()-t0:.0f}s")
        if scfg.get("save_each_epoch", True) and rank == 0:
            ep_dir = out_root.parent / f"{out_root.name}-ep{epoch}" if epoch < int(scfg.get("epochs", 1)) else out_root
            save_model_and_tokenizer(raw_model, tok, ep_dir)
            log(f"[sft] saved -> {ep_dir}")
        if is_ddp:
            dist.barrier()
    log(f"[sft] done in {(time.time()-t0)/60:.1f} min -> {out_root}")
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--train-jsonl", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    a = ap.parse_args()
    main(a.config, a.train_jsonl, a.output_dir, a.base_model, a.epochs, a.lr)
