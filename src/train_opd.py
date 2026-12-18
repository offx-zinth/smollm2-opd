"""Stage 2 - On-Policy Distillation (OPD).

Each step: (1) student SAMPLES completions to prompts from its own current policy
(on-policy), (2) a frozen teacher scores those exact student trajectories,
(3) student is updated to match the teacher on its own distribution.

Two modes (config opd.mode):

mode=kl (default): per-token divergence between student and teacher distributions
  over the student's tokens. Default teacher HuggingFaceTB/SmolLM2-1.7B-Instruct
  shares SmolLM2's tokenizer/vocab - REQUIRED for token-level KL (vocabularies must
  align position-by-position). Loss is differentiable directly (full-vocab KL),
  computed in lm_head chunks with per-chunk backward to bound logits memory:
      reverse KL (default, as in Thinking Machines' OPD):  KL(p_student || p_teacher)
      forward KL: KL(p_teacher || p_student);  js: Jensen-Shannon.

mode=reward: cross-tokenizer fallback (e.g. Qwen2.5-Coder-7B-Instruct-4bit teacher
  for a SmolLM2 student). Per-token KL is undefined across tokenizers, so the teacher
  contributes a sequence-level reward = mean logprob it assigns to the student's
  completion (+ optional verifier reward for math/code). Rewards are group-normalized
  over k samples of the same prompt (GRPO-style baseline, no reference model needed)
  and used as advantage weights on the student's completion logprob.

Start OPD from the Stage-1 SFT checkpoint (model.student_init): a raw base student
samples too poorly for on-policy signal to be useful.
"""
from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

from src.common import (amp_dtype, load_causal_lm, load_config, load_tokenizer,
                        pick_device, resolve, save_model_and_tokenizer, set_seed, KAGGLE_WORKING)
from src.data_io import read_jsonl
from src.model_utils import (completion_logprob_sum, encode_prompt, format_prompt,
                             teacher_completion_mean_logp)
from src.verify import verify_completion


def _backbone_and_head(model):
    backbone = getattr(model, "model", None) or getattr(model, "transformer", None) \
        or model.get_decoder()
    head = model.lm_head
    return backbone, head


def _divergence(logp_s: torch.Tensor, p_s: torch.Tensor, logp_t: torch.Tensor, p_t: torch.Tensor,
                direction: str) -> torch.Tensor:
    """Per-position divergence, [B, T]. Teacher tensors are detached (no_grad upstream)."""
    if direction == "reverse":
        return (p_s * (logp_s - logp_t)).sum(-1)
    if direction == "forward":
        return (p_t * (logp_t - logp_s)).sum(-1)
    if direction == "js":
        m = 0.5 * (p_s + p_t)
        logp_m = torch.log(m.clamp_min(1e-12))
        return 0.5 * (p_s * (logp_s - logp_m)).sum(-1) + 0.5 * (p_t * (logp_t - logp_m)).sum(-1)
    raise ValueError(f"unknown kl_direction {direction!r}")


@torch.no_grad()
def _generate_ids(model, tokenizer, prompt_ids_list: list[list[int]], max_new_tokens: int,
                  temperature: float, top_p: float, num_return: int = 1) -> list[list[int]]:
    """Left-padded batched sampling; returns full sequences (prompt+completion) as id lists.

    Left-pad counts are computed from known prompt lengths (generate expands rows
    prompt-major, k consecutive rows per prompt) - robust even when pad_token==eos_token,
    as it is for SmolLM2 (both <|im_end|>).
    """
    device = next(model.parameters()).device
    old = tokenizer.padding_side
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    maxlen = max(len(p) for p in prompt_ids_list)
    input_ids = torch.full((len(prompt_ids_list), maxlen), pad_id, dtype=torch.long)
    attn = torch.zeros_like(input_ids)
    for i, p in enumerate(prompt_ids_list):
        input_ids[i, maxlen - len(p):] = torch.tensor(p)
        attn[i, maxlen - len(p):] = 1
    was = model.training
    model.eval()
    gen_kw = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                  pad_token_id=pad_id, eos_token_id=tokenizer.eos_token_id,
                  num_return_sequences=num_return)
    if temperature > 0:
        gen_kw.update(temperature=max(temperature, 1e-4), top_p=top_p)
    try:
        out = model.generate(input_ids=input_ids.to(device), attention_mask=attn.to(device), **gen_kw)
    finally:
        tokenizer.padding_side = old
        if was:
            model.train()
    seqs = []
    for r, row in enumerate(out.tolist()):
        pad_count = maxlen - len(prompt_ids_list[r // num_return])
        seqs.append(row[pad_count:])
    return seqs


def _pad_right(seqs: list[list[int]], pad_id: int, device):
    maxlen = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), maxlen), pad_id, dtype=torch.long)
    attn = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        attn[i, :len(s)] = 1
    return ids.to(device), attn.to(device)


def opd_kl_step(student, teacher, seqs, prompt_lens, pad_id, cfg_opd, device, autocast_dtype, scaler=None):
    """One on-policy reverse-KL update. Returns (mean_kl float, mean_completion_tokens).
    Backward is called per lm_head chunk (grads accumulate in student params)."""
    input_ids, attn = _pad_right(seqs, pad_id, device)
    B, T = input_ids.shape
    s_back, s_head = _backbone_and_head(student)
    t_back, t_head = _backbone_and_head(teacher)
    with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=device.type == "cuda"):
        h_s = s_back(input_ids=input_ids, attention_mask=attn).last_hidden_state
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=device.type == "cuda"):
        h_t = t_back(input_ids=input_ids, attention_mask=attn).last_hidden_state

    # completion mask over TARGET positions (t predicts token t+1): positions plen-1 .. len-2
    mask = torch.zeros(B, T - 1, dtype=torch.bool, device=device)
    for i, plen in enumerate(prompt_lens):
        end = int(attn[i].sum().item()) - 1
        if end > plen - 1:
            mask[i, plen - 1:end] = True
    n_tok = int(mask.sum().item())
    if n_tok == 0:
        return 0.0, 0
    temp = float(cfg_opd.get("kl_temperature", 1.0)) ** 2  # T^2 scaling as in KD
    chunk = int(cfg_opd.get("kl_chunk_tokens", 4096))
    direction = cfg_opd.get("kl_direction", "reverse")
    total_kl = 0.0
    h_s = h_s[:, :-1]  # align: position t predicts token t+1
    h_t = h_t[:, :-1]
    flat_h_s = h_s.reshape(B * (T - 1), -1)
    flat_h_t = h_t.reshape(B * (T - 1), -1)
    flat_mask = mask.reshape(-1)
    idx = flat_mask.nonzero(as_tuple=True)[0]
    for start in range(0, len(idx), chunk):
        sel = idx[start:start + chunk]
        logits_s = s_head(flat_h_s[sel]).float()
        with torch.no_grad():
            logits_t = t_head(flat_h_t[sel]).float()
        logp_s = F.log_softmax(logits_s / math.sqrt(temp), dim=-1)
        logp_t = F.log_softmax(logits_t / math.sqrt(temp), dim=-1)
        p_s, p_t = logp_s.exp(), logp_t.exp()
        div = _divergence(logp_s, p_s, logp_t.detach(), p_t.detach(), direction)
        loss_chunk = div.mean() * temp * (len(sel) / n_tok)
        (scaler.scale(loss_chunk) if scaler is not None else loss_chunk).backward()
        total_kl += float(div.detach().mean()) * (len(sel) / n_tok)
    return total_kl, n_tok / max(B, 1)


def main(config_path: str | None = None, mode: str | None = None, steps: int | None = None,
         output_dir: str | None = None, teacher: str | None = None, student_init: str | None = None):
    cfg = load_config(config_path)
    ocfg = dict(cfg.get("opd") or {})
    if mode: ocfg["mode"] = mode
    if steps is not None: ocfg["steps"] = steps
    if teacher: ocfg["teacher"] = teacher
    if output_dir: ocfg["output_dir"] = output_dir
    set_seed(cfg.get("runtime", {}).get("seed", 17))
    rng = random.Random(cfg.get("runtime", {}).get("seed", 17) + 1)
    device = pick_device()
    autocast_dtype, needs_scaler = amp_dtype(device)
    print(f"[opd] mode={ocfg.get('mode','kl')} device={device} autocast={autocast_dtype}")

    student_name = student_init or cfg["model"].get("student_init") or cfg["model"]["base"]
    if student_name == cfg["model"]["base"]:
        print("[opd] WARNING starting from raw base model - Stage-1 SFT checkpoint recommended "
              "(set model.student_init). On-policy samples from the base model are mostly noise.")
    tok = load_tokenizer(cfg["model"]["base"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    student = load_causal_lm(student_name, dtype=torch.float32, device=device,
                             attn_implementation=cfg["model"].get("attn_implementation"))
    student.config.use_cache = False

    teacher_name = ocfg.get("teacher", "HuggingFaceTB/SmolLM2-1.7B-Instruct")
    teacher_tok = load_tokenizer(teacher_name)
    if ocfg.get("mode", "kl") == "kl":
        if len(teacher_tok) != len(tok) or teacher_tok.eos_token_id != tok.eos_token_id:
            raise RuntimeError(
                f"mode=kl needs a teacher sharing the student's tokenizer/vocab "
                f"(student vocab={len(tok)}, teacher={teacher_name} vocab={len(teacher_tok)}). "
                f"Use HuggingFaceTB/SmolLM2-1.7B-Instruct, or mode=reward for a cross-tokenizer teacher.")
    teacher_dtype = torch.float16 if device.type == "cuda" else torch.float32
    teacher = load_causal_lm(teacher_name, dtype=teacher_dtype, device=device,
                             attn_implementation=cfg["model"].get("attn_implementation"),
                             load_4bit=bool(ocfg.get("teacher_load_4bit")))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    prompts = read_jsonl(resolve(cfg["data"]["prompts_jsonl"]))
    print(f"[opd] {len(prompts)} prompts from {cfg['data']['prompts_jsonl']}")
    if not prompts:
        raise RuntimeError("empty prompts file - run prepare_data first")

    total_steps = int(ocfg.get("steps", 300))
    opt = torch.optim.AdamW(student.parameters(), lr=float(ocfg.get("lr", 5e-6)),
                            weight_decay=0.0, betas=(0.9, 0.999))
    warmup = max(1, int(total_steps * float(ocfg.get("warmup_ratio", 0.03))))
    def lr_lambda(s):
        if s < warmup: return s / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=needs_scaler) if device.type == "cuda" else None

    per_step = int(ocfg.get("prompts_per_step", 8))
    k = int(ocfg.get("samples_per_prompt", 1))
    max_new = int(ocfg.get("max_new_tokens", 512))
    max_len = cfg["data"].get("max_len", 2048)
    order = list(range(len(prompts)))
    rng.shuffle(order)
    cursor = 0
    t0 = time.time()

    for step in range(1, total_steps + 1):
        batch_prompts = []
        while len(batch_prompts) < per_step:
            if cursor >= len(order):
                rng.shuffle(order); cursor = 0
            rec = prompts[order[cursor]]; cursor += 1
            enc = encode_prompt(tok, rec["messages"], max_len - max_new)
            if enc is not None:
                batch_prompts.append((rec, enc))

        prompt_ids = [e["input_ids"] for _, e in batch_prompts]
        seqs = _generate_ids(student, tok, prompt_ids, max_new,
                             float(ocfg.get("temperature", 1.0)), float(ocfg.get("top_p", 0.95)), num_return=k)
        # regroup: generate returns prompts-major with k sequences each
        prompt_lens = []
        for i, (_, e) in enumerate(batch_prompts):
            prompt_lens += [e["prompt_len"]] * k
        opt.zero_grad(set_to_none=True)
        student.train()

        if ocfg.get("mode", "kl") == "kl":
            if k != 1:
                print("[opd] mode=kl uses k=1 (extra samples are just more prompts); forcing k=1", flush=True)
                k = 1
            kl_val, mean_len = opd_kl_step(student, teacher, seqs, prompt_lens, pad_id, ocfg, device, autocast_dtype, scaler=scaler)
            anchor_w = float(ocfg.get("sft_anchor", 0.0))
            if anchor_w > 0:
                ref_seqs, ref_lens = [], []
                for rec, enc in batch_prompts:
                    if rec.get("reference"):
                        ref_ids = tok(rec["reference"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
                        ref_seqs.append(enc["input_ids"] + ref_ids)
                        ref_lens.append(enc["prompt_len"])
                if ref_seqs:
                    r_ids, r_attn = _pad_right(ref_seqs, pad_id, device)
                    r_labels = r_ids.clone()
                    for i, pl in enumerate(ref_lens):
                        r_labels[i, :pl] = -100
                        r_labels[i, len(ref_seqs[i]):] = -100
                    with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=device.type == "cuda"):
                        ce = student(input_ids=r_ids, attention_mask=r_attn, labels=r_labels).loss
                    (scaler.scale(ce * anchor_w) if scaler is not None else ce * anchor_w).backward()
            if scaler is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
            metric = f"kl={kl_val:.4f} compl_tok={mean_len:.0f}"
        else:  # reward mode
            rewards: list[float] = []
            for idx_seq, s in enumerate(seqs):
                pi = idx_seq // k
                rec = batch_prompts[pi][0]
                completion_text = tok.decode(s[prompt_lens[idx_seq]:], skip_special_tokens=True)
                t_prompt = format_prompt(teacher_tok, rec["messages"])
                r_t = teacher_completion_mean_logp(teacher, teacher_tok, t_prompt, completion_text, device)
                r_v = verify_completion(completion_text, rec.get("verify"),
                                        code_timeout_s=int(cfg.get("rft", {}).get("code_timeout_s", 5)))
                rewards.append(r_t + 2.0 * r_v)
            # group-normalized advantages
            adv = []
            for i in range(len(batch_prompts)):
                g = rewards[i * k:(i + 1) * k]
                mu = sum(g) / len(g)
                sd = (sum((x - mu) ** 2 for x in g) / len(g)) ** 0.5 + 1e-6
                adv += [max(-2.0, min(2.0, (x - mu) / sd)) if k > 1 else x - mu for x in g]
            input_ids, attn = _pad_right(seqs, pad_id, device)
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=device.type == "cuda"):
                sums = completion_logprob_sum(student, input_ids, attn, prompt_lens)
                lens = torch.tensor([max(1, len(s) - pl) for s, pl in zip(seqs, prompt_lens)],
                                    dtype=torch.float32, device=device)
                adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
                loss = -(adv_t.detach() * (sums / lens)).mean()
            if scaler is not None:
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
            metric = f"reward={sum(rewards)/len(rewards):.3f} adv_abs={sum(abs(a) for a in adv)/len(adv):.3f}"
        sched.step()

        if step % 10 == 0 or step == 1:
            print(f"[opd] step {step}/{total_steps} {metric} elapsed={time.time()-t0:.0f}s lr={sched.get_last_lr()[0]:.2e}", flush=True)

    out = Path(ocfg.get("output_dir", "outputs/stage2_opd"))
    if not out.is_absolute() and KAGGLE_WORKING.exists():
        out = KAGGLE_WORKING / out  # preserve full relative path (outputs/stage2_opd)
    save_model_and_tokenizer(student, tok, out)
    print(f"[opd] done -> {out}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--mode", default=None, choices=["kl", "reward"])
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--student-init", default=None)
    a = ap.parse_args()
    main(a.config, a.mode, a.steps, a.output_dir, a.teacher, a.student_init)
