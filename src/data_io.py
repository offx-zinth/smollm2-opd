"""Unified trace format + JSONL IO.

Record (training):  {"messages":[{"role","content"},...],
                     "source": str, "domain": "reasoning|math|code|agent",
                     "meta": {...}}                      # meta may hold verify spec / reward
Prompt record (OPD/RFT): {"messages":[...prompt messages...],
                          "verify": {"type":"math","answer":"42"}
                                  | {"type":"code","tests":"assert ..."}
                                  | null,
                          "reference": "optional gold completion text" | null,
                          "source": str, "domain": str, "meta": {...}}
SFT uses all-but-last assistant turn as prompt and the last assistant turn as completion
(see model_utils.encode_example). Multi-turn agentic traces: only final turn is completed;
earlier turns are context (standard for trace SFT).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows: list[dict], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return p


def prompt_key(messages: list[dict]) -> str:
    text = " ".join(m.get("content", "") for m in messages)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def dedup(rows: list[dict], key_fn=prompt_key) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        k = key_fn(r.get("messages", []))
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def split_prompt_completion(messages: list[dict]) -> tuple[list[dict], str]:
    """Split chat messages into (prompt_messages, completion_text).

    The completion is the final assistant message. System/user/tool turns before it
    (and any earlier assistant turns, e.g. agentic trajectory history) stay in the prompt.
    """
    if not messages:
        raise ValueError("empty messages")
    last = messages[-1]
    if last.get("role") != "assistant":
        raise ValueError(f"last message must be assistant, got role={last.get('role')!r}")
    return messages[:-1], last.get("content", "")
