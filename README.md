# SmolLM2-360M-Instruct: frontier-trace SFT + On-Policy Distillation (OPD) on Kaggle GPUs

Train `HuggingFaceTB/SmolLM2-360M-Instruct` (360M, ChatML, vocab 49,152, ctx 8192) on
reasoning / agentic / code traces distilled from frontier models, in three stages:

| Stage | Script | What it does |
|---|---|---|
| 1. SFT (off-policy) | `src/train_sft.py` | Full fine-tune on frontier traces (Qwen4-35B-A3B rollouts v1, ToolACE), completion-only loss |
| 2. OPD (on-policy) | `src/train_opd.py` | Student samples its own completions; frozen teacher scores *those* trajectories; student updated toward teacher on its own distribution |
| 2-alt. RFT (on-policy) | `src/rollouts_rft.py` | Student samples k solutions, only verified-correct ones (math answer / code unit tests) are kept and re-SFT'd. No teacher needed |
| Eval | `src/evaluate.py` | GSM8K accuracy + MBPP pass@1, for base vs SFT vs OPD comparison |

No TRL dependency: training loops are explicit torch+transformers, so they survive
transformers major-version churn on Kaggle.

## Why two OPD modes?

Token-level KL distillation requires teacher and student to share a tokenizer/vocab —
per-token distributions must align position by position.

- **`mode=kl` (default)** — true per-token reverse-KL `KL(p_student ‖ p_teacher)` on
  student-sampled tokens (the OPD formulation; chunked lm_head with per-chunk backward).
  Teacher: `HuggingFaceTB/SmolLM2-1.7B-Instruct` — same tokenizer as the student
  (asserted in code), ~3.4 GB in fp16, comfortable on a Kaggle T4. You get a real
  frontier-*style* teacher only insofar as 1.7B goes; the frontier knowledge mainly
  enters via Stage 1.
- **`mode=reward`** — cross-tokenizer fallback for a stronger teacher, e.g.
  `Qwen/Qwen2.5-Coder-7B-Instruct` in 4-bit. The teacher assigns a mean logprob to each
  student completion (+ verifier reward for math/code); rewards are group-normalized
  over k samples/prompt and used as advantage weights. Sequence-level, so any tokenizer works.

Practical recommendation: Stage 1 SFT is where most gains come from. Then run RFT
(verifiers are free and exact for math/code) and/or OPD-KL. All three compose:
frontier SFT → OPD/RFT → SFT again occasionally beats either alone.

**Capacity honesty:** 360M parameters is tiny. Long frontier CoT (thousands of tokens)
will not be faithfully learned; expect format, short reasoning, and simple code to
improve, and measure with `eval` before/after each stage. The length filter
(`max_len: 2048`) deliberately drops very long traces — for this model size that is a feature.

## Datasets

`python train.py prepare` converts sources to unified JSONL
(`{"messages":[...], "source":..., "domain":..., "meta":...}`). Defaults in `configs/default.yaml`:

| Source | HF id | Domain | Notes |
|---|---|---|---|
| Qwen4 traces v1 | `shisuiki/Qwen4-35B-A3B-Traces` (`revision="v1"` pinned) | math / code / agent / reasoning | 312,219 BF16 rollouts by `Qwen/Qwen4-35B-A3B` (thinking math/code, SWE-agent trajectories, multi-turn chat) in 30 source-grouped parquet shards (2.41 GB). `main` is a different 632k corpus — v1 is pinned. Shards scanned strided until per-domain quotas met (cap 12, ~800 MB); chat modes only, `finish_reason="stop"` only, `<think>` preserved. Qwen token-id columns ignored — text re-tokenized with SmolLM2's tokenizer |
| ToolACE | `Team-ACE/ToolACE` | agentic tool calls | multi-turn kept as context, final assistant turn = completion |

No default source is gated. (Salesforce/xlam-function-calling-60k was avoided: it is gated.)

Qwen4-v1 caveats (verified against real shards):
- **No gold answers or unit tests in v1** — rollouts are unverified, so prompts from this
  source get `verify=None`. RFT (and the verifier bonus in OPD-reward) needs trusted-spec
  prompts: re-enable a legacy source below, or build a prompts file from GSM8K/MBPP train.
- `raw_completion` rows (prose/code continuations, no chat wrapper) are skipped by default.
- `swe_agent` prompts embed the whole trajectory prefix and are mostly >2048 tokens, so
  few survive at this model size (default agent quota 500, opportunistic) — ToolACE
  carries the short agentic traces.
- Legacy adapters for OpenThoughts3 / NuminaMath-CoT / OpenCodeInstruct are retained in
  `src/prepare_data.py` and re-enableable in config (commented out by default); they are
  the sources whose rows carry trusted verify specs.

## Kaggle runbook

1. New Notebook → Accelerator: **GPU T4 x2** (or P100). Settings → Internet: **On**
   (needed to download dataset shards; otherwise pre-upload parquet files as a Kaggle
   Dataset under `/kaggle/input/...` and point `data.*_jsonl` handling at local files —
   `resolve()` in `src/common.py` already searches `/kaggle/input`).
2. Get this code onto Kaggle: upload the `smollm2-opd/` folder as a Kaggle Dataset
   ("New Dataset" → upload zip), attach it, and run the setup cell of
   `notebooks/kaggle_smollm2_opd.ipynb` (it locates the repo in `/kaggle/working` or
   `/kaggle/input`). Or `git clone` your own fork if you push this folder to a repo.
3. Setup cell: `pip install -r requirements-kaggle.txt` — **do not reinstall torch**
   (Kaggle's image has the right CUDA build; reinstalling wastes quota and breaks things).
4. Run cells in order: prepare → sft → opd/rft → eval. Outputs land in `/kaggle/working/outputs/…`.
   Save the notebook output folder as a Dataset (or `huggingface_hub` push) before the session ends —
   `/kaggle/working` is wiped between sessions.
5. Session limits: ~12 h per session, ~30 GPU-hours/week. Stage 1 at defaults
   (~26k traces, 2 epochs, eff. batch 16) is the long pole; check steps/sec in the first
   minutes and resize `sources`/epochs accordingly. OPD at 300 steps × 8 prompts is
   generation-bound — expect it to be slower per example than SFT.

CLI equivalents (from repo root):

```bash
python train.py prepare
torchrun --standalone --nproc_per_node=2 train.py sft # both T4s via DDP -> outputs/stage1_sft
python train.py sft                                   # single-GPU/CPU fallback (same result, slower)
python train.py opd --mode kl --steps 300             # teacher SmolLM2-1.7B-Instruct
python train.py opd --mode reward --teacher Qwen/Qwen2.5-Coder-7B-Instruct --steps 200
torchrun --standalone --nproc_per_node=2 train.py rft --model outputs/stage1_sft --max-prompts 1000  # prompts sharded across GPUs
torchrun --standalone --nproc_per_node=2 train.py sft --train-jsonl data/rft_traces.jsonl --base-model outputs/stage1_sft
python train.py eval --model outputs/stage2_opd
```

Before Stage 2, set `model.student_init: /kaggle/working/outputs/stage1_sft` in the
config (or pass `--student-init` / `--model`). OPD from the raw base model wastes the
run: base-model samples are too noisy for useful on-policy signal.

## Config knobs that matter (`configs/default.yaml`)

- `model.max_len` / `data.max_len` — 2048 default. 4096 is possible on T4 with
  `sft.gradient_checkpointing: true` and smaller batch.
- Precision is auto-selected: **fp16 + GradScaler on T4/P100** (no bf16 hardware),
  bf16 on Ampere+ (L4/A100). Getting this wrong (forcing bf16 on T4) is the classic
  silent-perf-death on Kaggle.
- `sft.lr 1e-5` full FT; `opd.lr 5e-6` (on-policy updates use a lower LR).
- `opd.kl_direction`: `reverse` (default, mode-seeking, standard for OPD) | `forward` | `js`.
- `opd.sft_anchor > 0` — GKD-style mixing: add CE loss on the reference completion.
- `sft.lora: true` — PEFT LoRA path if you want cheaper checkpoints (`lr ~1e-4` then).

## Memory sanity (T4/P100, 15–16 GB)

- Student full FT: fp32 weights+grads+AdamW ≈ 6 GB per GPU; token-budget batches
  (≤8192 tokens, gradient checkpointing on) keep activations+49k-vocab logits within
  the remaining ~8 GB on a 15 GB T4. (16384-token batches OOM'd: fp32 logits alone ≈3.2 GB at 8×2048.)
- 2×T4: SFT and RFT use both GPUs via `torchrun` DDP / rank-sharded generation
  (length-grouped batches keep padding waste low; the two T4s have no NVLink but a
  360M model's gradient allreduce is cheap). OPD is single-GPU (student generates,
  teacher scores — sequential by design).
- OPD-reward with 7B-4bit teacher: ≈ 5 GB frozen + student training. Fine.

## Troubleshooting

- `mode=kl needs a teacher sharing the student's tokenizer` — by design; switch teacher or `mode=reward`.
- OOM in SFT → lower `per_device_batch`, enable `gradient_checkpointing`, drop `max_len`.
- Streaming hangs without internet → enable Internet in notebook settings, or pre-upload datasets.
- OPD loss looks flat → check samples first (`rft` prints pass@k; OPD prints reward/KL
  every 10 steps). Raise `temperature` if completions are degenerate, lower LR if KL explodes.
- Code verification executes model-generated code in a subprocess with timeout —
  acceptable on an ephemeral Kaggle box; never run RFT/eval on an exposed machine.

## Local smoke test (CPU, no GPU, tiny random models)

```bash
pip install torch transformers pyyaml tqdm   # CPU wheels fine
python tests/test_smoke.py                   # formatting/masking, adapters, verify, SFT step, OPD-KL step
```

## Files

```
train.py                  CLI dispatch: prepare|sft|opd|rft|eval
configs/default.yaml      single config for all stages
src/prepare_data.py       Qwen4-v1 shard loader + adapters (legacy sources retained, off by default)
src/train_sft.py          Stage 1: completion-only SFT (full FT or LoRA)
src/train_opd.py          Stage 2: on-policy distillation (KL and reward modes)
src/rollouts_rft.py       Stage 2-alt: verified rejection sampling -> new SFT data
src/verify.py             math answer check + sandboxed code execution
src/evaluate.py           GSM8K / MBPP
src/model_utils.py        ChatML formatting, masking, batched generation, logprob scoring
data/example_traces.jsonl tiny hand-written examples in unified format (for smoke tests, not training)
notebooks/kaggle_smollm2_opd.ipynb  click-through Kaggle notebook wrapping the CLI
```

Background reading (titles, no links): "On-Policy Distillation" (Thinking Machines, 2025);
GKD — "On-Policy Distillation of Language Models" (Agarwal et al., 2023); Qwen4-35B-A3B
rollout corpus card (`shisuiki/Qwen4-35B-A3B-Traces`) on Hugging Face.
