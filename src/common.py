"""Shared helpers: config, paths (Kaggle/local), dtype/device, model/tokenizer loading."""
from __future__ import annotations

import os
import random
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
KAGGLE_WORKING = Path("/kaggle/working")
KAGGLE_INPUT = Path("/kaggle/input")


def is_kaggle() -> bool:
    return KAGGLE_WORKING.exists() and os.environ.get("KAGGLE_KERNEL_RUN_TYPE") is not None or KAGGLE_WORKING.exists()


def working_dir() -> Path:
    """Where checkpoints/outputs go: /kaggle/working on Kaggle, ./outputs locally."""
    if KAGGLE_WORKING.exists():
        return KAGGLE_WORKING
    return REPO_ROOT / "outputs"


def resolve(path_str: str | Path) -> Path:
    """Resolve a config path: absolute as-is, else relative to repo root.
    If the file does not exist locally but a Kaggle input dataset with that
    name exists, return the Kaggle path (pre-uploaded dataset workflow)."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    local = REPO_ROOT / p
    if local.exists():
        return local
    if KAGGLE_INPUT.exists():
        cand = KAGGLE_INPUT / p.name
        if cand.exists():
            return cand
        hits = [d / p.name for d in KAGGLE_INPUT.iterdir() if (d / p.name).exists()]
        if hits:
            return hits[0]
    return local


def load_config(path: str | Path | None = None) -> dict:
    import yaml

    cfg_path = Path(path) if path else REPO_ROOT / "configs" / "default.yaml"
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype(device: torch.device, precision: str = "auto") -> tuple[torch.dtype, bool]:
    """(autocast dtype, needs GradScaler).

    Kaggle T4 (sm_75) and P100 (sm_60) have no bf16 tensor cores: use fp16+scaler.
    Ampere+ (A100, L4, ...) and CPU: bf16 autocast, no scaler.
    precision="fp16"/"bf16" forces the autocast dtype on CUDA (fp16 still gets a scaler);
    weights stay fp32 master regardless - pure-fp16 weights lose ~1e-5-scale AdamW
    updates to rounding (fp16 has ~3 decimal digits), so fp16 compute + fp32 master
    weights is both the fast and the stable configuration.
    """
    if device.type != "cuda":
        return torch.bfloat16, False
    if precision == "fp16":
        return torch.float16, True
    if precision == "bf16":
        return torch.bfloat16, False
    major = torch.cuda.get_device_capability(device)[0]
    if major >= 8:
        return torch.bfloat16, False
    return torch.float16, True


def _from_pretrained(model_cls, name_or_path, **kw):
    try:
        return model_cls.from_pretrained(name_or_path, dtype=kw.pop("dtype"), **kw)
    except TypeError:  # transformers < 5 uses torch_dtype=
        return model_cls.from_pretrained(name_or_path, torch_dtype=kw.pop("dtype"), **kw)


def load_tokenizer(name_or_path: str, local_files_only: bool = False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name_or_path, local_files_only=local_files_only, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_causal_lm(name_or_path: str, dtype: torch.dtype | None = None, device: torch.device | None = None,
                   attn_implementation: str | None = None, load_4bit: bool = False,
                   local_files_only: bool = False):
    from transformers import AutoModelForCausalLM

    kw: dict = {"local_files_only": local_files_only, "trust_remote_code": False}
    if attn_implementation:
        try:
            kw["attn_implementation"] = attn_implementation
        except Exception:
            pass
    if load_4bit:
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as e:
            raise RuntimeError("4-bit teacher needs bitsandbytes + transformers>=4.44. "
                               "pip install bitsandbytes (CUDA only) or set teacher_load_4bit=false.") from e
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        kw["dtype"] = torch.float16
    else:
        kw["dtype"] = dtype or torch.float32
    model = _from_pretrained(AutoModelForCausalLM, name_or_path, **kw)
    if device is not None:
        model = model.to(device)
    return model


def save_model_and_tokenizer(model, tokenizer, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(out)
    return out


def maybe_lora(model, r: int, alpha: int, lr_note: bool = True):
    """Wrap model in LoRA if peft is installed. Full FT is the default (360M fits easily)."""
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as e:
        raise RuntimeError("sft.lora=true needs peft: pip install peft") from e
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, bias="none",
                     task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return model
