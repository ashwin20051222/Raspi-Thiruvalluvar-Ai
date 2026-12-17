#!/usr/bin/env python3
"""Verify fine-tuning JSONL quality and/or live Qwen3.5-2B Q4_K_M inference via llama-server.

Modes:
  1. Static dataset audit (default / offline, zero external deps):
     python3 training/verify_gguf.py --check-dataset training/output/full/train.jsonl training/output/full/val.jsonl

  2. Live GGUF SSE inference smoke test against llama-server:
     python3 training/verify_gguf.py --endpoint http://127.0.0.1:8088/v1/chat/completions
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.prompts import (
    AGE_ADULT,
    AGE_KIDS,
    AGE_YOUTH,
    LANG_ENGLISH,
    LANG_TAMIL,
    VALID_AGE_GROUPS,
    VALID_LANGUAGES,
    build_system_prompt,
)

_THINK_RE = re.compile(r"</?think>", flags=re.IGNORECASE)
_MD_BOLD_RE = re.compile(r"\*\*[^*]+\*\*")
_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_BULLET_LINE_RE = re.compile(r"(?m)^\s*(?:[-•*▪◦●])\s+")
_EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E0-\U0001F1FF]")
_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")


def audit_dataset_splits(train_path: Path, val_path: Path) -> dict[str, object]:
    """Verify prompt alignment, cleanliness, formatting, and zero cross-split leakage."""
    if not train_path.exists():
        raise FileNotFoundError(f"Missing train JSONL: {train_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Missing val JSONL: {val_path}")

    train_pairs: set[tuple[str, str, str, str]] = set()
    val_pairs: set[tuple[str, str, str, str]] = set()
    lang_counts: Counter[str] = Counter()
    age_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    couplet_newline_count = 0
    errors: list[str] = []

    for split_name, path, pair_set in (
        ("train", train_path, train_pairs),
        ("val", val_path, val_pairs),
    ):
        row_count = 0
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                raw = raw.strip()
                if not raw:
                    continue
                row_count += 1
                obj = json.loads(raw)
                msgs = obj.get("messages")
                meta = obj.get("meta")
                if not isinstance(msgs, list) or len(msgs) != 3:
                    errors.append(f"{split_name}:{line_no}: expected 3 messages")
                    continue
                roles = [m.get("role") for m in msgs]
                if roles != ["system", "user", "assistant"]:
                    errors.append(f"{split_name}:{line_no}: invalid roles {roles}")
                    continue

                sys_txt, usr_txt, ast_txt = (str(m.get("content") or "") for m in msgs)
                if not usr_txt.strip() or not ast_txt.strip():
                    errors.append(f"{split_name}:{line_no}: empty user or assistant turn")
                    continue

                if not isinstance(meta, dict):
                    errors.append(f"{split_name}:{line_no}: missing meta dict")
                    continue

                lang = meta.get("language")
                age = meta.get("age_group")
                seed_kural = meta.get("seed_kural")
                if lang not in VALID_LANGUAGES or age not in VALID_AGE_GROUPS:
                    errors.append(f"{split_name}:{line_no}: invalid meta lang={lang!r} age={age!r}")
                    continue

                expected_sys = build_system_prompt(lang, age, seed_kural)
                if sys_txt != expected_sys:
                    errors.append(f"{split_name}:{line_no}: system prompt drift from Rust runtime")

                if _THINK_RE.search(ast_txt) or _THINK_RE.search(usr_txt):
                    errors.append(f"{split_name}:{line_no}: <think> tag detected")
                if _MD_BOLD_RE.search(ast_txt) or _MD_HEADING_RE.search(ast_txt) or _BULLET_LINE_RE.search(ast_txt):
                    errors.append(f"{split_name}:{line_no}: markdown or bullet prefix detected in assistant text")
                if _EMOJI_RE.search(ast_txt):
                    errors.append(f"{split_name}:{line_no}: emoji detected in assistant text")

                if lang == LANG_TAMIL and "\n" in ast_txt:
                    couplet_newline_count += 1

                if split_name == "train":
                    lang_counts[lang] += 1
                    age_counts[age] += 1
                    source_counts[str(meta.get("source") or "unknown")] += 1

                pair_set.add((lang, age, usr_txt.strip().casefold(), ast_txt.strip().casefold()))

                if len(errors) >= 25:
                    break

        if row_count == 0:
            errors.append(f"{split_name}: 0 rows")

    overlap = len(train_pairs & val_pairs)
    if overlap > 0:
        errors.append(f"Cross-split leakage: {overlap} identical (lang, age, user, assistant) rows in both train & val")

    if errors:
        raise AssertionError("Dataset audit failed:\n  - " + "\n  - ".join(errors[:25]))

    return {
        "train_unique_pairs": len(train_pairs),
        "val_unique_pairs": len(val_pairs),
        "cross_split_overlap": overlap,
        "tamil_couplet_newline_rows": couplet_newline_count,
        "train_by_language": dict(sorted(lang_counts.items())),
        "train_by_age_group": dict(sorted(age_counts.items())),
        "train_by_source": dict(sorted(source_counts.items())),
    }


def _stream_sse_completion(
    endpoint: str,
    *,
    lang: str,
    age: str,
    query: str,
    seed_kural: int | None = None,
    max_tokens: int = 160,
    timeout_s: float = 45.0,
) -> dict[str, object]:
    payload = {
        "model": "Qwen3.5-2B-Q4_K_M",
        "stream": True,
        "temperature": 0.3,
        "max_tokens": max_tokens,
        "enable_thinking": False,
        "reasoning_format": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": build_system_prompt(lang, age, seed_kural)},
            {"role": "user", "content": query},
        ],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    t0 = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            tok = delta.get("content") or ""
            if tok:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(tok)

    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    raw_text = "".join(chunks).strip()
    # Qwen3.5 non-thinking template emits an empty `<think>\n\n</think>\n\n` prefix before content;
    # strip empty delimiter markers only so any real reasoning leak still triggers `_THINK_RE`.
    text = re.sub(r"^(?:<think>\s*</think>\s*)+", "", raw_text, flags=re.IGNORECASE).strip()
    return {
        "text": text,
        "ttft_ms": round(ttft_ms or (elapsed_s * 1000.0), 1),
        "total_ms": round(elapsed_s * 1000.0, 1),
        "chunks": len(chunks),
        "tokens_per_sec_approx": round(len(chunks) / elapsed_s, 2),
    }


def run_live_smoke(endpoint: str) -> list[dict[str, object]]:
    """Query a running llama-server with 8 bilingual age-tier & boundary prompts."""
    prompts = [
        (LANG_TAMIL, AGE_KIDS, "குறள் 391 பற்றி சிறுவருக்கு கதையாக சொல்லு.", 391),
        (LANG_TAMIL, AGE_YOUTH, "பரீட்சையில் வெற்றி பெற திருக்குறள் தரும் அறிவுரை என்ன?", None),
        (LANG_TAMIL, AGE_ADULT, "திருக்குறள் 1036 கூறும் உழவுத் தொழில் பெருமை என்ன?", 1036),
        (LANG_TAMIL, AGE_ADULT, "திருக்குறள் எண் 1500 சொல்லுங்கள்.", None),
        (LANG_ENGLISH, AGE_KIDS, "Tell me a short story about Thirukkural on speaking kindly.", 79),
        (LANG_ENGLISH, AGE_YOUTH, "How does Thirukkural help students stay focused and consistent?", None),
        (LANG_ENGLISH, AGE_ADULT, "Summarize Thirukkural's philosophy on ethical leadership.", None),
        (LANG_ENGLISH, AGE_YOUTH, "Tell me Thirukkural number 1450.", None),
    ]
    results = []
    for lang, age, query, seed_kural in prompts:
        res = _stream_sse_completion(endpoint, lang=lang, age=age, query=query, seed_kural=seed_kural)
        text = str(res["text"])
        if _THINK_RE.search(text):
            raise AssertionError(f"Thinking tag leaked in live output for {query!r}: {text!r}")
        if not text:
            raise AssertionError(f"Empty response for {query!r}")
        if lang == LANG_TAMIL and not _TAMIL_RE.search(text):
            raise AssertionError(f"Expected Tamil script response for {query!r}, got: {text!r}")
        results.append({"lang": lang, "age": age, "query": query, **res})
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify JSONL dataset splits and/or live Qwen3.5-2B GGUF.")
    parser.add_argument(
        "--check-dataset",
        nargs=2,
        metavar=("TRAIN_JSONL", "VAL_JSONL"),
        type=Path,
        help="Validate train.jsonl and val.jsonl alignment, cleanliness, and zero overlap",
    )
    parser.add_argument(
        "--endpoint",
        default=None,
        help="Optional running OpenAI-compatible SSE endpoint (e.g. http://127.0.0.1:8088/v1/chat/completions)",
    )
    args = parser.parse_args(argv)

    if not args.check_dataset and not args.endpoint:
        parser.error("Provide --check-dataset TRAIN VAL and/or --endpoint URL")

    if args.check_dataset:
        report = audit_dataset_splits(args.check_dataset[0], args.check_dataset[1])
        print("[verify_gguf] Dataset audit PASSED:")
        print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.endpoint:
        try:
            results = run_live_smoke(args.endpoint)
        except urllib.error.URLError as exc:
            print(f"[verify_gguf] Endpoint unreachable ({args.endpoint}): {exc}", file=sys.stderr)
            return 2
        print("[verify_gguf] Live GGUF inference smoke PASSED:")
        print(json.dumps(results, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
