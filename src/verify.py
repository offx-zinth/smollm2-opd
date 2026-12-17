"""Verification of sampled completions: math answers and code unit tests.
Used by RFT (rejection sampling) and optionally as an additive reward in OPD-reward mode.
Code execution runs in a subprocess with a timeout on an ephemeral Kaggle/CPU box -
never expose those completions to anything beyond this sandbox role.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path


def extract_math_answer(text: str) -> str | None:
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m:
        return m[-1].strip()
    # last standalone number-ish token as fallback
    nums = re.findall(r"-?[\d,]*\.?\d+", text.replace(",", ""))
    return nums[-1] if nums else None


def normalize_number(s: str | None) -> str | None:
    if s is None:
        return None
    s = s.strip().replace(",", "").replace("$", "").replace("%", "")
    try:
        v = float(s)
        return str(int(v)) if v == int(v) else str(v)
    except ValueError:
        return s.lower()


def check_math(completion: str, gold_answer: str) -> bool:
    return normalize_number(extract_math_answer(completion)) == normalize_number(str(gold_answer))


def extract_code_block(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    if blocks:
        return blocks[0]
    return text  # raw code without fences


def check_code(completion: str, tests: str, timeout_s: int = 5) -> bool:
    """Run extracted code + tests in a subprocess. True iff exit code 0 within timeout."""
    program = extract_code_block(completion) + "\n\n" + (tests or "")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sol.py"
        p.write_text(program)
        try:
            r = subprocess.run([sys.executable, str(p)], cwd=td, timeout=timeout_s,
                               capture_output=True, text=True,
                               stdin=subprocess.DEVNULL)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False
        except Exception:
            return False


def verify_completion(completion: str, spec: dict | None, code_timeout_s: int = 5) -> float:
    """Return 1.0/0.0 reward; 0.0 if no spec (unverifiable prompts are not used by RFT)."""
    if not spec:
        return 0.0
    t = spec.get("type")
    if t == "math":
        return 1.0 if check_math(completion, spec.get("answer", "")) else 0.0
    if t == "code":
        return 1.0 if check_code(completion, spec.get("tests", ""), timeout_s=code_timeout_s) else 0.0
    return 0.0


def make_verify_spec(domain: str, meta: dict) -> dict | None:
    if domain == "math" and meta.get("answer") is not None:
        return {"type": "math", "answer": str(meta["answer"])}
    if domain == "code" and meta.get("tests"):
        return {"type": "code", "tests": str(meta["tests"])}
    return None
