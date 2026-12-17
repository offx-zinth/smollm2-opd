"""Download frontier-model trace datasets and convert to unified JSONL.

Primary source (default):
  qwen4_traces  shisuiki/Qwen4-35B-A3B-Traces, revision="v1" pinned (main is a different,
                larger corpus). 312,219 BF16 rollouts by Qwen/Qwen4-35B-A3B: thinking math/code,
                SWE-agent trajectories, multi-turn chat. Schema per row:
                {prompt, response (decoded text, special tokens preserved), source, mode,
                 reasoning_effort, finish_reason, prompt_len/response_len/total_len (Qwen tokens),
                 prompt_token_ids/response_token_ids (Qwen vocab - NOT reused for SmolLM2;
                 text is re-tokenized with the student's tokenizer)}.
                Shards are source-grouped, so we download a strided subset of shards and
                sample per-domain/per-source stratified, instead of taking a stream head.
                Defaults: chat modes only (raw_completion prose/code continuations skipped),
                finish_reason == "stop" only (length-truncated rollouts dropped),
                <think> blocks preserved (chat_think prompts end with an open <think>
                that the response completes - reconstructed in the adapter).
                NOTE: v1 rows carry no gold answers/unit tests (rollouts are unverified),
                so prompts derived from this source get verify=None. RFT/OPD-reward
                verification needs trusted-spec prompts (legacy sources below, or
                GSM8K/MBPP-derived prompt files).

Legacy optional sources (adapters retained, off by default; schema-verified):
  open_thoughts3      open-thoughts/OpenThoughts3-1.2M
                      {conversations:[{from,value}], domain, source, difficulty}  (28GB total -> STREAMED, take N)
  open_thoughts2      open-thoughts/OpenThoughts2-1M  {conversations, question, source}
  numina_math         AI-MO/NuminaMath-CoT            {problem, solution, messages, source}
  open_code_instruct  nvidia/OpenCodeInstruct          {input, output, unit_tests,
                                                       tests_execution_status, average_test_score} (5M rows -> streamed)
  toolace             Team-ACE/ToolACE                 {system, conversations:[{from,value}]}

Unified output record: {"messages":[...], "source":..., "domain":..., "meta":{...}}
Prompts file additionally carries "verify" when a checkable answer/tests exist.
"""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common import load_config, resolve, load_tokenizer  # noqa: E402
from src.data_io import write_jsonl, dedup  # noqa: E402
from src.verify import make_verify_spec  # noqa: E402


# ---------- pure row adapters (unit-tested, no network) ----------

def _map_role(v: str) -> str:
    return {"human": "user", "gpt": "assistant", "system": "system"}.get(v, v)


def messages_from_conversations(convs: list[dict]) -> list[dict]:
    out = []
    for c in convs:
        role = c.get("role") or c.get("from")
        content = c.get("content") or c.get("value") or ""
        if role and content:
            out.append({"role": _map_role(role), "content": content})
    return out


def adapt_open_thoughts(row: dict) -> dict | None:
    msgs = messages_from_conversations(row.get("conversations") or [])
    if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
        return None
    domain_raw = (row.get("domain") or "").lower()
    domain = {"math": "math", "code": "code", "puzzle": "reasoning"}.get(domain_raw, "reasoning")
    answer = None
    m = re.search(r"\\boxed\{([^{}]+)\}", msgs[-1]["content"])
    if m and domain == "math":
        answer = m.group(1)
    return {"messages": msgs, "source": "open_thoughts", "domain": domain,
            "meta": {"difficulty": row.get("difficulty"), "answer": answer}}


def adapt_numina(row: dict) -> dict | None:
    msgs = messages_from_conversations(row.get("messages") or [])
    if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
        return None
    m = re.search(r"\\boxed\{([^{}]+)\}", msgs[-1]["content"])
    return {"messages": msgs, "source": "numina_math", "domain": "math",
            "meta": {"answer": m.group(1) if m else None, "origin": row.get("source")}}


def adapt_open_code_instruct(row: dict) -> dict | None:
    status = str(row.get("tests_execution_status") or "").lower()
    if status and "pass" not in status:
        return None
    score = row.get("average_test_score")
    if score is not None and float(score) < 0.8:
        return None
    inp, out = (row.get("input") or "").strip(), (row.get("output") or "").strip()
    if not inp or not out:
        return None
    return {"messages": [{"role": "user", "content": inp}, {"role": "assistant", "content": out}],
            "source": "open_code_instruct", "domain": "code",
            "meta": {"tests": row.get("unit_tests") or ""}}


def adapt_toolace(row: dict) -> dict | None:
    msgs = []
    if row.get("system"):
        msgs.append({"role": "system", "content": row["system"]})
    msgs += messages_from_conversations(row.get("conversations") or [])
    if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
        return None
    return {"messages": msgs, "source": "toolace", "domain": "agent", "meta": {}}


ADAPTERS = {
    "open_thoughts3": ("open-thoughts/OpenThoughts3-1.2M", adapt_open_thoughts),
    "open_thoughts2": ("open-thoughts/OpenThoughts2-1M", adapt_open_thoughts),
    "numina_math": ("AI-MO/NuminaMath-CoT", adapt_numina),
    "open_code_instruct": ("nvidia/OpenCodeInstruct", adapt_open_code_instruct),
    "toolace": ("Team-ACE/ToolACE", adapt_toolace),
}


# ---------- shisuiki/Qwen4-35B-A3B-Traces (revision="v1") ----------

QWEN4_REPO = "shisuiki/Qwen4-35B-A3B-Traces"

# v1 `source` bucket -> unified domain (buckets per v1 README prompt mix)
QWEN4_SOURCE_DOMAIN = {
    "math_openmath": "math", "math_openr1": "math", "math_gsm8k_train": "math", "nemotron_math": "math",
    "code_magicoder": "code", "code_oss_instruct": "code", "opencode": "code", "code_mbpp_train": "code",
    "raw_code": "code",
    "swe_agent": "agent",
    "openthoughts3": "reasoning", "chat_ultrachat_mt": "reasoning", "chat_ultrachat_1t": "reasoning",
    "chat_slimorca": "reasoning", "tulu3_chat": "reasoning", "nemotron_stem": "reasoning",
    "longalign_think": "reasoning", "longalign_nothink": "reasoning",
    "raw_prose_fw_edu": "reasoning", "raw_prose_fw_web": "reasoning", "raw_prose_wiki": "reasoning",
    "raw_prose_cosmo": "reasoning", "raw_doc": "reasoning", "raw_synth": "reasoning",
    "raw_synth_long": "reasoning",
}

_CHAT_SEG_RE = re.compile(r"<\|im_start\|>(system|user|assistant|tool)\s*\n(.*?)(?:<\|im_end\|>|$)", re.S)


def _clean_qwen_response(text: str) -> str:
    out = (text or "").strip()
    changed = True
    while changed and out:
        changed = False
        for special in ("<|im_end|>", "<|endoftext|>"):
            if out.endswith(special):
                out = out[: -len(special)].rstrip()
                changed = True
    return out


def parse_qwen_chat_prompt(prompt_text: str):
    """Parse a Qwen4 chat-rendered prompt into (messages, think_prefix).

    chat_think prompts end with '<|im_start|>assistant\\n<think>' (response completes the
    think block) -> think_prefix='<think>' must be prepended to the completion.
    chat_nothink prompts end with '<|im_start|>assistant\\n<think></think>' -> no prefix.
    Consecutive system turns (e.g. 'Reasoning effort...' + agent instructions in
    swe_agent rows) are merged into one system message.
    Returns None if no chat markers are found.
    """
    segs = [(role, content) for role, content in _CHAT_SEG_RE.findall(prompt_text or "")]
    if not segs:
        return None
    think_prefix = ""
    if segs[-1][0] == "assistant":
        last = segs[-1][1].strip()
        if last == "<think>":
            think_prefix = "<think>"
            segs = segs[:-1]
        elif last in ("<think></think>", ""):
            segs = segs[:-1]
    messages: list[dict] = []
    for role, content in segs:
        if role == "system" and messages and messages[-1]["role"] == "system":
            messages[-1]["content"] = messages[-1]["content"] + "\n\n" + content
        else:
            messages.append({"role": role, "content": content})
    return messages, think_prefix


def adapt_qwen4_traces(row: dict, include_raw: bool = False, stop_only: bool = True) -> dict | None:
    """One v1 row -> unified record, or None if filtered out.

    Qwen token-id columns are deliberately ignored (different vocab than SmolLM2);
    the decoded prompt/response text is re-tokenized downstream by the student tokenizer.
    meta carries no answer/tests: v1 rollouts are unverified, so no trusted verify spec.
    """
    if stop_only and (row.get("finish_reason") or "stop") != "stop":
        return None
    source = row.get("source") or ""
    domain = QWEN4_SOURCE_DOMAIN.get(source, "reasoning")
    response = _clean_qwen_response(row.get("response") or "")
    if not response:
        return None
    mode = row.get("mode") or ""
    meta = {"answer": None, "tests": "", "qwen4_source": source, "mode": mode,
            "reasoning_effort": row.get("reasoning_effort"), "finish_reason": row.get("finish_reason"),
            "qwen_total_len": row.get("total_len")}
    if mode == "raw_completion":
        if not include_raw:
            return None  # prose/code continuations without chat wrapper: off-target for chat SFT
        prompt = (row.get("prompt") or "").strip()
        if not prompt:
            return None
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
    else:
        parsed = parse_qwen_chat_prompt(row.get("prompt") or "")
        if parsed is None:
            return None
        prompt_msgs, think_prefix = parsed
        if not prompt_msgs:
            return None
        messages = prompt_msgs + [{"role": "assistant", "content": think_prefix + response}]
    return {"messages": messages, "source": "qwen4_traces_v1", "domain": domain, "meta": meta}


def _pick_strided(files: list[str], k: int) -> list[str]:
    if k >= len(files) or k <= 0:
        return files
    idx = sorted({round(i * (len(files) - 1) / (k - 1)) for i in range(k)}) if k > 1 else [0]
    return [files[i] for i in idx]


def _stride_order(files: list[str], first_k: int) -> list[str]:
    """All files ordered by stride priority: the first_k strided picks come first,
    then progressively finer strides fill in the rest. Lets the loader scan in this
    order and stop as soon as per-domain quotas are met."""
    order, seen = [], set()
    k = max(1, first_k)
    while len(order) < len(files):
        for f in _pick_strided(files, k):
            if f not in seen:
                seen.add(f)
                order.append(f)
        k *= 2
    return order


def _stratified_take(records: list[dict], per_domain: dict, rng: random.Random) -> list[dict]:
    """Per-domain quota, round-robin across sources within the domain (shards are
    source-grouped, so a plain head-take would bias the mix)."""
    by_domain_source: dict[tuple, list[dict]] = {}
    for r in records:
        by_domain_source.setdefault((r["domain"], (r.get("meta") or {}).get("qwen4_source", r["source"])), []).append(r)
    for v in by_domain_source.values():
        rng.shuffle(v)
    out: list[dict] = []
    for domain, quota in (per_domain or {}).items():
        buckets = [v for (d, _), v in by_domain_source.items() if d == domain]
        taken = 0
        while taken < int(quota) and any(buckets):
            for b in buckets:
                if b and taken < int(quota):
                    out.append(b.pop())
                    taken += 1
            buckets = [b for b in buckets if b]
    return out


def _load_qwen4_records(spec: dict, max_len: int, rng: random.Random) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    revision = str(spec.get("revision", "v1"))
    per_domain = spec.get("per_domain") or {"math": 8000, "code": 8000, "agent": 4000, "reasoning": 6000}
    include_raw = bool(spec.get("include_raw", False))
    stop_only = bool(spec.get("finish_stop_only", True))
    first_k = int(spec.get("shards_to_scan", 10))
    max_shards = int(spec.get("max_shards_to_scan", 30))

    files = [f for f in HfApi().list_repo_files(QWEN4_REPO, repo_type="dataset", revision=revision)
             if f.endswith(".parquet")]
    if not files:
        raise RuntimeError(f"no parquet files in {QWEN4_REPO}@{revision}")
    max_shards = min(max_shards, len(files))
    order = _stride_order(sorted(files), first_k)
    print(f"[prepare] qwen4_traces@{revision}: {len(files)} shards total, stride-order scan "
          f"(first_k={first_k}, max_shards={max_shards})", flush=True)

    cols = ["source", "mode", "reasoning_effort", "finish_reason", "total_len", "prompt", "response"]
    records: list[dict] = []
    from collections import Counter
    domain_counts: Counter = Counter()
    for si, f in enumerate(order[:max_shards]):
        path = hf_hub_download(repo_id=QWEN4_REPO, filename=f, repo_type="dataset", revision=revision)
        table = pq.read_table(path, columns=cols)  # token-id columns excluded (Qwen vocab, huge)
        kept_here = 0
        for row in table.to_pylist():
            # cheap prefilter on Qwen token counts; exact SmolLM2-token filter runs in main()
            if row.get("total_len") is not None and int(row["total_len"]) > int(max_len * 1.3):
                continue
            rec = adapt_qwen4_traces(row, include_raw=include_raw, stop_only=stop_only)
            if rec is not None:
                records.append(rec)
                domain_counts[rec["domain"]] += 1
                kept_here += 1
        print(f"[prepare]   [{si+1}] {f}: kept {kept_here} (candidates by domain: {dict(domain_counts)})", flush=True)
        if all(domain_counts.get(d, 0) >= int(q) for d, q in per_domain.items()):
            print("[prepare]   per-domain quotas satisfied by candidates; stopping shard scan", flush=True)
            break

    kept = _stratified_take(records, per_domain, rng)
    print(f"[prepare] qwen4_traces@{revision}: stratified take {len(kept)} from {len(records)} candidates "
          f"per_domain={per_domain}", flush=True)
    return kept


def _load_rows_streaming(ds_name: str, n: int):
    from datasets import load_dataset

    ds = load_dataset(ds_name, split="train", streaming=True)
    rows = []
    for row in ds:
        rows.append(row)
        if len(rows) >= n * 3:   # over-fetch: adapters/filtering drop some rows
            break
    return rows


def to_prompt_record(rec: dict) -> dict:
    verify = make_verify_spec(rec.get("domain", ""), rec.get("meta") or {})
    return {"messages": rec["messages"][:-1], "verify": verify,
            "reference": rec["messages"][-1].get("content", ""),
            "source": rec.get("source"), "domain": rec.get("domain"), "meta": rec.get("meta") or {}}


def main(config_path: str | None = None, sources_override: dict | None = None):
    cfg = load_config(config_path)
    dcfg = cfg["data"]
    counts: dict[str, int] = sources_override or dcfg.get("sources") or {}
    rng = random.Random(dcfg.get("seed", 17))

    all_records: list[dict] = []
    for key, n_want in counts.items():
        if not n_want:
            continue
        if key == "qwen4_traces":
            spec = n_want if isinstance(n_want, dict) else {
                "per_domain": {"math": int(n_want * 0.3), "code": int(n_want * 0.3),
                               "agent": int(n_want * 0.15), "reasoning": int(n_want * 0.25)}}
            try:
                kept = _load_qwen4_records(spec, int(dcfg.get("max_len", 2048)), rng)
            except Exception as e:
                print(f"[prepare] WARNING could not load {QWEN4_REPO}@{spec.get('revision', 'v1')}: {e}. "
                      f"Enable internet in Kaggle notebook settings or pre-upload shards.", flush=True)
                continue
            all_records += kept
            continue
        if key not in ADAPTERS:
            raise ValueError(f"unknown source {key!r}; choices: {sorted(ADAPTERS)} + ['qwen4_traces']")
        ds_name, adapter = ADAPTERS[key]
        print(f"[prepare] streaming {n_want} rows from {ds_name} ...", flush=True)
        try:
            rows = _load_rows_streaming(ds_name, int(n_want))
        except Exception as e:
            # e.g. no internet on Kaggle: user must pre-upload. Fail loudly per-source, continue others.
            print(f"[prepare] WARNING could not stream {ds_name}: {e}. "
                  f"Enable internet in Kaggle notebook settings or pre-upload as a Kaggle dataset.", flush=True)
            continue
        kept = [r for r in (adapter(r) for r in rows) if r][: int(n_want)]
        print(f"[prepare] {key}: kept {len(kept)}/{len(rows)} streamed rows", flush=True)
        all_records += kept

    rng.shuffle(all_records)
    all_records = dedup(all_records)
    max_len = dcfg.get("max_len", 2048)

    # Length filter needs the real tokenizer; skip if offline and tokenizer unavailable.
    try:
        tok = load_tokenizer(cfg["model"]["base"])
        from src.model_utils import encode_example
        filtered = [r for r in all_records if encode_example(tok, r["messages"], max_len) is not None]
        print(f"[prepare] length filter (<= {max_len} tok): {len(filtered)}/{len(all_records)} kept", flush=True)
        all_records = filtered
    except Exception as e:
        print(f"[prepare] WARNING skipping token-length filter ({e}); train_sft.py will filter", flush=True)

    n_held = min(200, max(10, len(all_records) // 50))
    heldout, train = all_records[:n_held], all_records[n_held:]

    train_path = resolve(dcfg["train_jsonl"]); prompts_path = resolve(dcfg["prompts_jsonl"]); held_path = resolve(dcfg["heldout_jsonl"])
    write_jsonl(train, train_path)
    write_jsonl([to_prompt_record(r) for r in train], prompts_path)
    write_jsonl(heldout, held_path)
    from collections import Counter
    print("[prepare] train:", len(train), Counter(r["domain"] for r in train))
    print("[prepare] prompts:", len(train), " heldout:", len(heldout))
    print(f"[prepare] wrote {train_path}\n              {prompts_path}\n              {held_path}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    main(a.config)
