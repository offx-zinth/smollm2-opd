"""CLI dispatch: prepare | sft | opd | rft | eval.
Examples (Kaggle or local):
  python train.py prepare
  python train.py sft
  python train.py sft --train-jsonl data/rft_traces.jsonl --base-model outputs/stage1_sft
  python train.py opd --mode kl --steps 300
  python train.py opd --mode reward --teacher Qwen/Qwen2.5-Coder-7B-Instruct --steps 200
  python train.py rft --model outputs/stage1_sft --max-prompts 500
  python train.py eval --model outputs/stage2_opd
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    cmd, rest = sys.argv[1], sys.argv[2:]
    # pass through remaining args by re-dispatching to each module's argparse
    import argparse
    if cmd == "prepare":
        from src.prepare_data import main as m
        ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None)
        a = ap.parse_args(rest); m(a.config)
    elif cmd == "sft":
        from src.train_sft import main as m
        ap = argparse.ArgumentParser()
        ap.add_argument("--config", default=None); ap.add_argument("--train-jsonl", default=None)
        ap.add_argument("--output-dir", default=None); ap.add_argument("--base-model", default=None)
        ap.add_argument("--epochs", type=int, default=None); ap.add_argument("--lr", type=float, default=None)
        a = ap.parse_args(rest); m(a.config, a.train_jsonl, a.output_dir, a.base_model, a.epochs, a.lr)
    elif cmd == "opd":
        from src.train_opd import main as m
        ap = argparse.ArgumentParser()
        ap.add_argument("--config", default=None); ap.add_argument("--mode", default=None, choices=["kl", "reward"])
        ap.add_argument("--steps", type=int, default=None); ap.add_argument("--output-dir", default=None)
        ap.add_argument("--teacher", default=None); ap.add_argument("--student-init", default=None)
        a = ap.parse_args(rest); m(a.config, a.mode, a.steps, a.output_dir, a.teacher, a.student_init)
    elif cmd == "rft":
        from src.rollouts_rft import main as m
        ap = argparse.ArgumentParser()
        ap.add_argument("--config", default=None); ap.add_argument("--model", default=None)
        ap.add_argument("--prompts-jsonl", default=None); ap.add_argument("--output-jsonl", default=None)
        ap.add_argument("--max-prompts", type=int, default=None)
        a = ap.parse_args(rest); m(a.config, a.model, a.prompts_jsonl, a.output_jsonl, a.max_prompts)
    elif cmd == "eval":
        from src.evaluate import main as m
        ap = argparse.ArgumentParser()
        ap.add_argument("--config", default=None); ap.add_argument("--model", default=None)
        ap.add_argument("--skip-code", action="store_true")
        a = ap.parse_args(rest); m(a.config, a.model, a.skip_code)
    else:
        raise SystemExit(f"unknown command {cmd!r}; expected prepare|sft|opd|rft|eval")


if __name__ == "__main__":
    main()
