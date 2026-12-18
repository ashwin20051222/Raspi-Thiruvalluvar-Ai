#!/usr/bin/env python3
"""Modular bilingual dataset builder for Raspi Thiruvalluvar (Phase 5).

Ingests:
  1. All *.json / *.jsonl files in training_datasets/ (including
     thirukkural_kids_teens_adults_qa_{en,ta}.json with Kids/Youth/Adult mapping,
     thirukkural_qa_dataset_{english,tamil}.json, and any newly dropped files)
  2. Any extra JSON/JSONL files supplied via repeatable --extra-qa-json
  3. Read-only data/thirukkural.db (1,330 Kurals x Kids/Youth/Adult x TA/EN)
  4. seed_data/knowledge_base.json (45 bilingual Thirukkural/Tamil heritage entries)
  5. Curated bilingual boundary & out-of-scope grounding examples (3A)

Outputs Qwen3.5 ChatML-ready train.jsonl, val.jsonl, and dataset_stats.json
without modifying data/, seed_data/, training_datasets/, or shipping crates.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import sys
import tempfile
from typing import Any, Iterator
import zipfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.boundary_examples import generate_boundary_examples
from training.prompts import (
    AGE_ADULT,
    AGE_KIDS,
    AGE_YOUTH,
    LANG_ENGLISH,
    LANG_TAMIL,
    build_system_prompt,
    infer_age_group,
    is_unspecified_age_label,
    normalize_age_group,
    normalize_language,
)
from training.text_clean import (
    clean_spoken_text,
    ensure_terminal_punctuation,
    weave_practical_note,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASETS_DIR = REPO_ROOT / "training_datasets"
DEFAULT_DB_PATH = REPO_ROOT / "data" / "thirukkural.db"
DEFAULT_KB_PATH = REPO_ROOT / "seed_data" / "knowledge_base.json"
DEFAULT_OUT_DIR = REPO_ROOT / "training" / "output" / "full"

_SKIP_STATUSES = {"needs_verification", "rejected", "invalid", "unverified", "draft"}
_APPROVED_QUALITY_STATUSES = {"accepted", "verified", "approved"}
_TAMIL_SCRIPT_RE = re.compile(r"[\u0B80-\u0BFF]")
_PARIMEL_TRUNC_MARKER = "பரிமேலழகர் உரை நுட்பம்:"
_WS_NORM_RE = re.compile(r"\s+")
_BLANK_RUN_RE = re.compile(r"_{3,}")
_BLANK_PLACEHOLDER = "\uFFF0KURALBLANK\uFFF0"
_STREAM_SIZE_THRESHOLD_BYTES = 150 * 1024 * 1024


def _make_record(
    *,
    lang: str,
    age: str,
    question: str,
    answer: str,
    source: str,
    seed_kural: int | None = None,
    status: str = "verified",
    intent: str = "",
    explicit_age: bool = True,
) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": build_system_prompt(lang, age, seed_kural)},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        "meta": {
            "source": source,
            "language": lang,
            "age_group": age,
            "seed_kural": seed_kural,
            "status": status,
            "intent": intent,
            "_explicit_age": explicit_age,
        },
    }


def _exact_and_content_keys(rec: dict[str, Any]) -> tuple[str, str]:
    msgs = rec["messages"]
    meta = rec["meta"]
    norm_u = _WS_NORM_RE.sub(" ", msgs[1]["content"].strip().casefold())
    norm_a = _WS_NORM_RE.sub(" ", msgs[2]["content"].strip().casefold())
    exact_payload = f"{meta['language']}|{meta['age_group']}|{norm_u}|{norm_a}"
    content_payload = f"{meta['language']}|{norm_u}|{norm_a}"
    return (
        hashlib.sha256(exact_payload.encode("utf-8")).hexdigest(),
        hashlib.sha256(content_payload.encode("utf-8")).hexdigest(),
    )


def _clean_preserving_blanks(text: str, *, lang: str, preserve_couplets: bool) -> str:
    """Run clean_spoken_text while preserving fill-in-the-blank underscores (______)."""
    if "___" not in text:
        return clean_spoken_text(text, lang=lang, preserve_couplets=preserve_couplets)
    masked = _BLANK_RUN_RE.sub(_BLANK_PLACEHOLDER, text)
    cleaned = clean_spoken_text(masked, lang=lang, preserve_couplets=preserve_couplets)
    return cleaned.replace(_BLANK_PLACEHOLDER, "______")


def _iter_stream_json_or_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Stream JSON objects line-by-line in binary/UTF-8-ignore mode.

    Handles both JSONL and line-delimited JSON arrays (stripping trailing `,`),
    skipping or stopping cleanly on corrupted binary tail lines without ever
    calling `json.load()` on the whole file.
    """
    valid_count = 0
    consecutive_corrupt = 0
    with path.open("rb") as fh:
        for raw_bytes in fh:
            if b"\x00" in raw_bytes:
                if valid_count > 0:
                    consecutive_corrupt += 1
                    if consecutive_corrupt >= 200:
                        break
                continue
            line = raw_bytes.decode("utf-8", errors="ignore").strip()
            if not line or line in ("[", "]", ","):
                continue
            if line.endswith(","):
                line = line[:-1].rstrip()
            if not line.startswith("{"):
                if valid_count > 0:
                    consecutive_corrupt += 1
                    if consecutive_corrupt >= 200:
                        break
                continue
            try:
                obj = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                if valid_count > 0:
                    consecutive_corrupt += 1
                    if consecutive_corrupt >= 200:
                        break
                continue
            if isinstance(obj, dict):
                valid_count += 1
                consecutive_corrupt = 0
                yield obj


def _stream_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    """Materialize streamed JSON objects from a large or possibly-truncated file."""
    return list(_iter_stream_json_or_jsonl(path))


def _load_json_or_jsonl(path: Path, *, stream: bool = False) -> list[dict[str, Any]]:
    if stream or path.stat().st_size >= _STREAM_SIZE_THRESHOLD_BYTES:
        return _stream_json_or_jsonl(path)

    if path.suffix.casefold() == ".jsonl":
        items: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                raw = raw.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                if not isinstance(obj, dict):
                    raise ValueError(f"{path}:{line_no}: expected JSON object, got {type(obj).__name__}")
                items.append(obj)
        return items

    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return _stream_json_or_jsonl(path)

    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    if isinstance(data, dict):
        for key in ("data", "records", "items", "examples", "rows"):
            val = data.get(key)
            if isinstance(val, list):
                return [r for r in val if isinstance(r, dict)]
        return [data]
    raise ValueError(f"{path}: unsupported top-level JSON type {type(data).__name__}")


def _stratified_subsample(
    rows: list[dict[str, Any]],
    limit: int,
    seed: int,
) -> list[dict[str, Any]]:
    if limit <= 0 or len(rows) <= limit:
        return list(rows)

    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        age = str(r.get("age_group") or "auto")
        status = str(r.get("verification_status") or "verified")
        buckets[(age, status)].append(r)

    rng = random.Random(seed)
    total = len(rows)
    picked: list[dict[str, Any]] = []
    remainder_pool: list[dict[str, Any]] = []

    for key in sorted(buckets.keys()):
        bucket = list(buckets[key])
        rng.shuffle(bucket)
        quota = max(1, int(limit * (len(bucket) / total))) if len(bucket) > 0 else 0
        quota = min(quota, len(bucket))
        picked.extend(bucket[:quota])
        remainder_pool.extend(bucket[quota:])

    if len(picked) > limit:
        rng.shuffle(picked)
        return picked[:limit]

    if len(picked) < limit and remainder_pool:
        rng.shuffle(remainder_pool)
        picked.extend(remainder_pool[: limit - len(picked)])

    return picked


def _is_tanglish_only_output(raw_lang: str | None, answer_text: str) -> bool:
    """Return True when a record explicitly outputs romanized Tanglish without Tamil script."""
    if not raw_lang:
        return False
    val = raw_lang.strip().casefold()
    if val in ("ta_latn", "en->ta_latn", "ta->ta_latn"):
        return len(_TAMIL_SCRIPT_RE.findall(answer_text)) < 3
    return False


def _resolve_bilingual_lang(raw_lang: str | None, user_text: str, answer_text: str) -> str:
    """Map dataset language tags (including code-mixed/Tanglish->Tamil) to 'ta' or 'en'."""
    if raw_lang:
        val = raw_lang.strip().casefold()
        if val in ("ta", "tam", "tamil", "ta-in", "தமிழ்"):
            return LANG_TAMIL
        if val in ("en", "eng", "english", "en-us", "en-in", "en-gb"):
            return LANG_ENGLISH
        if val in ("ta_latn->ta", "ta_en->ta", "ta_en"):
            return LANG_TAMIL if len(_TAMIL_SCRIPT_RE.findall(answer_text)) >= 3 else LANG_ENGLISH
    return normalize_language(None, f"{answer_text} {user_text}")


def _parse_qa_row(
    row: dict[str, Any],
    source_name: str,
    stats: Counter[str],
) -> list[dict[str, Any]]:
    status = str(row.get("verification_status") or "verified").strip().casefold()
    if status in _SKIP_STATUSES:
        stats[f"skipped:{source_name}:{status}"] += 1
        return []

    quality = row.get("quality")
    if isinstance(quality, dict):
        q_status = str(quality.get("status") or "accepted").strip().casefold()
        if q_status in _SKIP_STATUSES or q_status not in _APPROVED_QUALITY_STATUSES:
            stats[f"skipped:{source_name}:quality_{q_status}"] += 1
            return []

    # Case 1: Pre-formatted messages list (2-turn, 3-turn with system, or multi-turn -> Turn 1)
    if isinstance(row.get("messages"), list):
        msgs = row["messages"]
        user_msg = ""
        asst_msg = ""
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).strip()
            content = str(m.get("content", "")).strip()
            if role == "user" and not user_msg:
                user_msg = content
            elif role == "assistant" and user_msg and not asst_msg:
                asst_msg = content
                break
        if not user_msg or not asst_msg:
            stats[f"skipped:{source_name}:empty_messages"] += 1
            return []

        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        raw_lang = meta.get("language") or row.get("language")
        if _is_tanglish_only_output(str(raw_lang) if raw_lang else None, asst_msg):
            stats[f"skipped:{source_name}:tanglish_output"] += 1
            return []

        lang = _resolve_bilingual_lang(str(raw_lang) if raw_lang else None, user_msg, asst_msg)
        raw_age = meta.get("age_group") or row.get("age_group")
        age = normalize_age_group(str(raw_age) if raw_age is not None else None)
        q_clean = clean_spoken_text(user_msg, lang=lang, preserve_couplets=False)
        a_clean = ensure_terminal_punctuation(clean_spoken_text(asst_msg, lang=lang, preserve_couplets=True))
        if not q_clean or not a_clean:
            stats[f"skipped:{source_name}:empty_after_clean"] += 1
            return []
        has_explicit_age = age is not None
        if age is None:
            age = infer_age_group(
                str(row.get("category") or ""),
                str(meta.get("intent") or row.get("intent") or ""),
                q_clean,
            )
        seed_kural = meta.get("seed_kural")
        if seed_kural is not None:
            seed_kural = int(seed_kural)
        return [
            _make_record(
                lang=lang,
                age=age,
                question=q_clean,
                answer=a_clean,
                source=source_name,
                seed_kural=seed_kural,
                status=status,
                intent=str(meta.get("intent") or row.get("intent") or row.get("category") or ""),
                explicit_age=has_explicit_age,
            )
        ]

    # Case 1b: Structured standalone_qa.jsonl schema (nested question/answer dicts)
    if isinstance(row.get("question"), dict) and isinstance(row.get("answer"), dict):
        q_obj = row["question"]
        a_obj = row["answer"]
        q_raw = str(q_obj.get("text") or "").strip()
        a_raw = str(a_obj.get("text") or "").strip()
        if not q_raw or not a_raw:
            stats[f"skipped:{source_name}:empty_nested_qa"] += 1
            return []
        a_lang_raw = str(a_obj.get("language") or q_obj.get("language") or "")
        if _is_tanglish_only_output(a_lang_raw, a_raw):
            stats[f"skipped:{source_name}:tanglish_output"] += 1
            return []
        lang = _resolve_bilingual_lang(a_lang_raw, q_raw, a_raw)
        q_clean = clean_spoken_text(q_raw, lang=lang, preserve_couplets=False)
        a_clean = ensure_terminal_punctuation(clean_spoken_text(a_raw, lang=lang, preserve_couplets=True))
        if not q_clean or not a_clean:
            stats[f"skipped:{source_name}:empty_after_clean"] += 1
            return []
        intent = str(row.get("primary_intent") or "")
        age = infer_age_group(intent, "", q_clean)
        return [
            _make_record(
                lang=lang,
                age=age,
                question=q_clean,
                answer=a_clean,
                source=source_name,
                seed_kural=None,
                status=status,
                intent=intent,
                explicit_age=False,
            )
        ]

    # Case 1c: Structured multi-turn conversations.jsonl schema (extract clean self-contained Turn 1)
    if isinstance(row.get("turns"), list) and row["turns"]:
        first_turn = row["turns"][0]
        if not isinstance(first_turn, dict):
            stats[f"skipped:{source_name}:invalid_turn"] += 1
            return []
        q_raw = str(first_turn.get("message") or "").strip()
        resp = first_turn.get("expected_response")
        a_raw = str(resp.get("text") if isinstance(resp, dict) else "").strip()
        if not q_raw or not a_raw:
            stats[f"skipped:{source_name}:empty_turn1"] += 1
            return []
        a_lang_raw = str((resp.get("language") if isinstance(resp, dict) else None) or first_turn.get("language") or "")
        if _is_tanglish_only_output(a_lang_raw, a_raw):
            stats[f"skipped:{source_name}:tanglish_output"] += 1
            return []
        lang = _resolve_bilingual_lang(a_lang_raw, q_raw, a_raw)
        q_clean = clean_spoken_text(q_raw, lang=lang, preserve_couplets=False)
        a_clean = ensure_terminal_punctuation(clean_spoken_text(a_raw, lang=lang, preserve_couplets=True))
        if not q_clean or not a_clean:
            stats[f"skipped:{source_name}:empty_after_clean"] += 1
            return []
        scenario = str(row.get("scenario_type") or "")
        age = infer_age_group(scenario, "", q_clean)
        return [
            _make_record(
                lang=lang,
                age=age,
                question=q_clean,
                answer=a_clean,
                source=source_name,
                seed_kural=None,
                status=status,
                intent=scenario,
                explicit_age=False,
            )
        ]

    # Case 2: Bilingual pair schema (question_ta/answer_ta + question_en/answer_en)
    if ("question_ta" in row and "answer_ta" in row) or ("question_en" in row and "answer_en" in row):
        out: list[dict[str, Any]] = []
        raw_age = normalize_age_group(row.get("age_group") or row.get("age_tier"))
        cat = str(row.get("category") or "")
        intent = str(row.get("intent") or "")
        for lang_code, q_key, a_key in (
            (LANG_TAMIL, "question_ta", "answer_ta"),
            (LANG_ENGLISH, "question_en", "answer_en"),
        ):
            q_raw = str(row.get(q_key) or "").strip()
            a_raw = str(row.get(a_key) or "").strip()
            if not q_raw or not a_raw:
                continue
            age = raw_age or infer_age_group(cat, intent, q_raw)
            q_clean = clean_spoken_text(q_raw, lang=lang_code, preserve_couplets=False)
            a_clean = ensure_terminal_punctuation(
                clean_spoken_text(a_raw, lang=lang_code, preserve_couplets=True)
            )
            if q_clean and a_clean:
                out.append(
                    _make_record(
                        lang=lang_code,
                        age=age,
                        question=q_clean,
                        answer=a_clean,
                        source=source_name,
                        status=status,
                        intent=intent,
                    )
                )
        if not out:
            stats[f"skipped:{source_name}:empty_bilingual"] += 1
        return out

    # Case 2b: Rich Kural QA schema (e.g. tamil_f_1.json with kural_numbers, topic, category)
    if "kural_numbers" in row and isinstance(row.get("question"), str) and isinstance(row.get("answer"), str):
        q_raw = row["question"].strip()
        a_raw = row["answer"].strip()
        if not q_raw or not a_raw:
            stats[f"skipped:{source_name}:missing_qa"] += 1
            return []

        raw_lang = row.get("language") or row.get("lang")
        if _is_tanglish_only_output(str(raw_lang) if raw_lang else None, a_raw):
            stats[f"skipped:{source_name}:tanglish_output"] += 1
            return []

        lang = _resolve_bilingual_lang(str(raw_lang) if raw_lang else None, q_raw, a_raw)
        if lang == LANG_TAMIL and len(_TAMIL_SCRIPT_RE.findall(a_raw)) < 3:
            stats[f"skipped:{source_name}:tanglish_output"] += 1
            return []

        q_clean = _clean_preserving_blanks(q_raw, lang=lang, preserve_couplets=False)
        a_clean = ensure_terminal_punctuation(_clean_preserving_blanks(a_raw, lang=lang, preserve_couplets=True))
        if not q_clean or not a_clean:
            stats[f"skipped:{source_name}:empty_after_clean"] += 1
            return []

        seed_kural: int | None = None
        kural_nums = row.get("kural_numbers")
        if isinstance(kural_nums, list) and kural_nums:
            first_k = kural_nums[0]
            if isinstance(first_k, int) and not isinstance(first_k, bool) and 1 <= first_k <= 1330:
                seed_kural = first_k

        category = str(row.get("category") or "")
        topic = str(row.get("topic") or "")
        raw_age = row.get("age_group") or row.get("age_tier") or row.get("audience")
        age = normalize_age_group(str(raw_age) if raw_age is not None else None)
        has_explicit_age = age is not None
        if age is None:
            age_blob = f"{category} {topic} {q_clean}".casefold()
            if any(k in age_blob for k in ("சிறுவர்", "குழந்தை", "kid", "child")):
                age = AGE_KIDS
            else:
                age = infer_age_group(category, topic, q_clean)

        return [
            _make_record(
                lang=lang,
                age=age,
                question=q_clean,
                answer=a_clean,
                source=source_name,
                seed_kural=seed_kural,
                status=status,
                intent=category,
                explicit_age=has_explicit_age,
            )
        ]

    # Case 3: Standard single-language QA (Kids/Teens/Adults JSON, 50K Q&A JSON, instruction/output, prompt/response)
    q_raw = str(
        row.get("question") or row.get("instruction") or row.get("prompt") or ""
    ).strip()
    a_raw = str(
        row.get("answer") or row.get("output") or row.get("response") or ""
    ).strip()
    if not q_raw or not a_raw:
        stats[f"skipped:{source_name}:missing_qa"] += 1
        return []

    inp = str(row.get("input") or "").strip()
    if inp:
        q_raw = f"{q_raw}\n{inp}"

    lang = normalize_language(row.get("language") or row.get("lang"), f"{q_raw} {a_raw}")
    raw_age = row.get("age_group") or row.get("age_tier") or row.get("audience")
    raw_age_str = str(raw_age) if raw_age is not None else None
    age = normalize_age_group(raw_age_str)
    if raw_age_str is not None and not is_unspecified_age_label(raw_age_str) and age is None:
        raise ValueError(f"{source_name}: unrecognized age_group {raw_age!r}")
    has_explicit_age = age is not None
    if age is None:
        age = infer_age_group(
            str(row.get("category") or ""),
            str(row.get("intent") or ""),
            q_raw,
        )

    note = row.get("practical_takeaway") or row.get("practical_example")
    note_str = str(note).strip() if note is not None else None

    q_clean = clean_spoken_text(q_raw, lang=lang, preserve_couplets=False)
    a_clean = ensure_terminal_punctuation(weave_practical_note(a_raw, note_str, lang))
    if not q_clean or not a_clean:
        stats[f"skipped:{source_name}:empty_after_clean"] += 1
        return []

    return [
        _make_record(
            lang=lang,
            age=age,
            question=q_clean,
            answer=a_clean,
            source=source_name,
            seed_kural=None,
            status=status,
            intent=str(row.get("intent") or ""),
            explicit_age=has_explicit_age,
        )
    ]


def load_json_datasets(
    dataset_files: list[Path],
    *,
    max_per_json: int | None,
    seed: int,
    stats: Counter[str],
) -> list[dict[str, Any]]:
    """Load, stratify (if capped), map ages, and normalize prose from all JSON files."""
    collected: list[dict[str, Any]] = []
    for idx, path in enumerate(dataset_files):
        raw_rows = _load_json_or_jsonl(path)
        stats[f"raw:{path.name}"] = len(raw_rows)
        if max_per_json is not None and max_per_json > 0:
            raw_rows = _stratified_subsample(raw_rows, max_per_json, seed + idx * 97)
        for row in raw_rows:
            parsed = _parse_qa_row(row, path.name, stats)
            collected.extend(parsed)
            stats[f"accepted:{path.name}"] += len(parsed)
    return collected


def _clean_adult_reflection_ta(reflection_ta: str, meaning_solomon: str) -> str:
    """Drop the truncated Parimelazhagar excerpt and replace with clean complete commentary."""
    s = reflection_ta or ""
    if _PARIMEL_TRUNC_MARKER in s:
        head = s.split(_PARIMEL_TRUNC_MARKER, 1)[0].strip()
        if head and head.endswith("..."):
            head = head[:-3].strip()
        sol = clean_spoken_text(meaning_solomon or "", lang=LANG_TAMIL, preserve_couplets=False)
        if sol:
            sol = ensure_terminal_punctuation(sol)
            head = ensure_terminal_punctuation(head) if head else ""
            return f"{head} சாலமன் பாப்பையா விளக்கம்: {sol}".strip()
        return ensure_terminal_punctuation(head)
    if s.rstrip().endswith("..."):
        trimmed = s.rstrip()[:-3].rstrip()
        last_period = trimmed.rfind(".")
        if last_period > 30:
            return trimmed[: last_period + 1]
    return ensure_terminal_punctuation(s)


def _first_sentences(text: str, max_sentences: int = 2) -> str:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    if not parts:
        return text.strip()
    return " ".join(parts[:max_sentences])


def load_sqlite_kural_records(db_path: Path, stats: Counter[str]) -> list[dict[str, Any]]:
    """Generate Kids/Youth/Adult Tamil & English training rows from read-only thirukkural.db."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite corpus not found: {db_path}")

    uri = f"file:{db_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute(
            """
            SELECT
                k.number,
                k.line1_ta,
                k.line2_ta,
                k.meaning_mu_va,
                k.meaning_solomon,
                k.translation_en,
                k.explanation_en,
                COALESCE(a.name_ta, '') AS adhikaram_ta,
                COALESCE(a.name_en, '') AS adhikaram_en,
                COALESCE(c.simple_meaning_ta, '') AS simple_meaning_ta,
                COALESCE(c.simple_meaning_en, '') AS simple_meaning_en,
                COALESCE(c.kutty_story_ta, '') AS kutty_story_ta,
                COALESCE(c.kutty_story_en, '') AS kutty_story_en,
                COALESCE(c.moral_ta, '') AS moral_ta,
                COALESCE(c.moral_en, '') AS moral_en,
                COALESCE(y.analysis_ta, '') AS analysis_ta,
                COALESCE(y.analysis_en, '') AS analysis_en,
                COALESCE(y.action_tip_ta, '') AS action_tip_ta,
                COALESCE(y.action_tip_en, '') AS action_tip_en,
                COALESCE(ad.reflection_ta, '') AS reflection_ta,
                COALESCE(ad.reflection_en, '') AS reflection_en
            FROM kurals k
            LEFT JOIN adhikarams a ON a.id = k.adhikaram_id
            LEFT JOIN kural_child c ON c.kural_number = k.number
            LEFT JOIN kural_youth y ON y.kural_number = k.number
            LEFT JOIN kural_adult ad ON ad.kural_number = k.number
            ORDER BY k.number ASC
            """
        ).fetchall()
    finally:
        conn.close()

    q_templates_ta_kids = (
        "குறள் {n} பற்றி சிறுவர்களுக்கான கதையுடன் சொல்லு.",
        "திருக்குறள் {n}-ஐ எளிய கதையாக விளக்கு.",
        "'{adh_ta}' அதிகாரத்தில் வரும் குறள் {n} என்ன சொல்கிறது?",
    )
    q_templates_en_kids = (
        "Tell me Kural {n} with a simple story for kids.",
        "Explain Thirukkural {n} in an easy story.",
        "What lesson does Kural {n} from {adh_en} teach children?",
    )
    q_templates_ta_youth = (
        "மாணவர்களுக்கும் இளைஞர்களுக்கும் குறள் {n} தரும் வாழ்க்கைப் பாடம் என்ன?",
        "திருக்குறள் {n} மற்றும் அதன் நடைமுறைப் பொருளைக் கூறுங்கள்.",
        "'{adh_ta}' குறள் {n}-ஐ இன்று எப்படிப் பின்பற்றலாம்?",
    )
    q_templates_en_youth = (
        "What does Kural {n} teach students and young adults?",
        "Explain Thirukkural {n} and how to apply it daily.",
        "How is Kural {n} from {adh_en} useful for youth today?",
    )
    q_templates_ta_adult = (
        "திருக்குறள் {n}-இன் ஆழமான பொருளும் தத்துவமும் என்ன?",
        "'{adh_ta}' அதிகாரம் குறள் {n} உரையுடன் விளக்குங்கள்.",
        "குறள் {n} கூறும் அறநெறிச் சிந்தனையைத் தெளிவுபடுத்துக.",
    )
    q_templates_en_adult = (
        "Explain the deeper philosophy of Thirukkural {n}.",
        "Share Kural {n} from {adh_en} with its ethical reflection.",
        "What timeless insight does Kural {n} offer adult readers?",
    )

    out: list[dict[str, Any]] = []
    for row in rows:
        (
            num,
            line1_ta,
            line2_ta,
            meaning_mu_va,
            meaning_solomon,
            translation_en,
            explanation_en,
            adh_ta,
            adh_en,
            simple_ta,
            simple_en,
            story_ta,
            story_en,
            moral_ta,
            moral_en,
            analysis_ta,
            analysis_en,
            action_ta,
            action_en,
            reflection_ta,
            reflection_en,
        ) = row

        n = int(num)
        couplet_ta = ensure_terminal_punctuation(f"{line1_ta.strip()}\n{line2_ta.strip()}")

        # Tamil Kids
        q_tk = q_templates_ta_kids[n % 3].format(n=n, adh_ta=adh_ta)
        story_ta_short = _first_sentences(clean_spoken_text(story_ta, lang=LANG_TAMIL, preserve_couplets=False), 2)
        moral_ta_clean = clean_spoken_text(moral_ta, lang=LANG_TAMIL, preserve_couplets=False)
        simple_ta_clean = clean_spoken_text(simple_ta, lang=LANG_TAMIL, preserve_couplets=False)
        a_tk = (
            f"குறள் {n}:\n{couplet_ta}\n"
            f"{ensure_terminal_punctuation(simple_ta_clean)} "
            f"{ensure_terminal_punctuation(story_ta_short)} "
            f"{ensure_terminal_punctuation(moral_ta_clean)}"
        ).strip()
        out.append(
            _make_record(
                lang=LANG_TAMIL,
                age=AGE_KIDS,
                question=q_tk,
                answer=a_tk,
                source="sqlite_db",
                seed_kural=n,
                intent="db_kural_story",
            )
        )

        # English Kids
        q_ek = q_templates_en_kids[n % 3].format(n=n, adh_en=adh_en)
        story_en_short = _first_sentences(clean_spoken_text(story_en, lang=LANG_ENGLISH, preserve_couplets=False), 2)
        moral_en_clean = clean_spoken_text(moral_en, lang=LANG_ENGLISH, preserve_couplets=False)
        simple_en_clean = clean_spoken_text(simple_en, lang=LANG_ENGLISH, preserve_couplets=False)
        a_ek = (
            f"Kural {n} from {adh_en} teaches: {ensure_terminal_punctuation(simple_en_clean)} "
            f"{ensure_terminal_punctuation(story_en_short)} "
            f"{ensure_terminal_punctuation(moral_en_clean)}"
        ).strip()
        out.append(
            _make_record(
                lang=LANG_ENGLISH,
                age=AGE_KIDS,
                question=q_ek,
                answer=a_ek,
                source="sqlite_db",
                seed_kural=n,
                intent="db_kural_story",
            )
        )

        # Tamil Youth
        q_ty = q_templates_ta_youth[n % 3].format(n=n, adh_ta=adh_ta)
        mu_va_clean = clean_spoken_text(meaning_mu_va, lang=LANG_TAMIL, preserve_couplets=False)
        action_ta_clean = clean_spoken_text(action_ta, lang=LANG_TAMIL, preserve_couplets=False)
        analysis_ta_short = _first_sentences(clean_spoken_text(analysis_ta, lang=LANG_TAMIL, preserve_couplets=False), 2)
        a_ty = (
            f"குறள் {n}:\n{couplet_ta}\n"
            f"பொருள்: {ensure_terminal_punctuation(mu_va_clean)} "
            f"{ensure_terminal_punctuation(analysis_ta_short)} "
            f"{ensure_terminal_punctuation(action_ta_clean)}"
        ).strip()
        out.append(
            _make_record(
                lang=LANG_TAMIL,
                age=AGE_YOUTH,
                question=q_ty,
                answer=a_ty,
                source="sqlite_db",
                seed_kural=n,
                intent="db_kural_youth",
            )
        )

        # English Youth
        q_ey = q_templates_en_youth[n % 3].format(n=n, adh_en=adh_en)
        trans_en_clean = clean_spoken_text(translation_en, lang=LANG_ENGLISH, preserve_couplets=False)
        analysis_en_short = _first_sentences(clean_spoken_text(analysis_en, lang=LANG_ENGLISH, preserve_couplets=False), 2)
        action_en_clean = clean_spoken_text(action_en, lang=LANG_ENGLISH, preserve_couplets=False)
        a_ey = (
            f"Kural {n} translates as: {ensure_terminal_punctuation(trans_en_clean)} "
            f"{ensure_terminal_punctuation(analysis_en_short)} "
            f"{ensure_terminal_punctuation(action_en_clean)}"
        ).strip()
        out.append(
            _make_record(
                lang=LANG_ENGLISH,
                age=AGE_YOUTH,
                question=q_ey,
                answer=a_ey,
                source="sqlite_db",
                seed_kural=n,
                intent="db_kural_youth",
            )
        )

        # Tamil Adult (uses cleaned non-truncated commentary)
        q_ta = q_templates_ta_adult[n % 3].format(n=n, adh_ta=adh_ta)
        refl_ta_clean = clean_spoken_text(
            _clean_adult_reflection_ta(reflection_ta, meaning_solomon),
            lang=LANG_TAMIL,
            preserve_couplets=False,
        )
        a_ta = (
            f"குறள் {n}:\n{couplet_ta}\n"
            f"{ensure_terminal_punctuation(refl_ta_clean)}"
        ).strip()
        out.append(
            _make_record(
                lang=LANG_TAMIL,
                age=AGE_ADULT,
                question=q_ta,
                answer=a_ta,
                source="sqlite_db",
                seed_kural=n,
                intent="db_kural_adult",
            )
        )

        # English Adult
        q_ea = q_templates_en_adult[n % 3].format(n=n, adh_en=adh_en)
        expl_en_clean = clean_spoken_text(explanation_en, lang=LANG_ENGLISH, preserve_couplets=False)
        refl_en_clean = clean_spoken_text(reflection_en, lang=LANG_ENGLISH, preserve_couplets=False)
        a_ea = (
            f"{ensure_terminal_punctuation(refl_en_clean)} "
            f"In summary: {ensure_terminal_punctuation(expl_en_clean)}"
        ).strip()
        out.append(
            _make_record(
                lang=LANG_ENGLISH,
                age=AGE_ADULT,
                question=q_ea,
                answer=a_ea,
                source="sqlite_db",
                seed_kural=n,
                intent="db_kural_adult",
            )
        )

    stats["accepted:sqlite_db"] = len(out)
    return out


def load_knowledge_base_records(kb_path: Path, stats: Counter[str]) -> list[dict[str, Any]]:
    """Load bilingual Thirukkural heritage & biography facts from seed_data/knowledge_base.json."""
    if not kb_path.exists():
        raise FileNotFoundError(f"knowledge_base.json not found: {kb_path}")

    entries = _load_json_or_jsonl(kb_path)
    out: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        cat = str(entry.get("category") or "knowledge_base")
        ages = (AGE_KIDS, AGE_YOUTH, AGE_ADULT) if cat == "biography" else (AGE_YOUTH if idx % 2 == 0 else AGE_ADULT,)
        for age in ages:
            for lang_code, qk, ak in (
                (LANG_TAMIL, "question_ta", "answer_ta"),
                (LANG_ENGLISH, "question_en", "answer_en"),
            ):
                q = clean_spoken_text(str(entry.get(qk) or ""), lang=lang_code, preserve_couplets=False)
                a = ensure_terminal_punctuation(
                    clean_spoken_text(str(entry.get(ak) or ""), lang=lang_code, preserve_couplets=True)
                )
                if q and a:
                    out.append(
                        _make_record(
                            lang=lang_code,
                            age=age,
                            question=q,
                            answer=a,
                            source="knowledge_base",
                            seed_kural=None,
                            intent=cat,
                        )
                    )
    stats["accepted:knowledge_base"] = len(out)
    return out


def _collect_v2_subsources(
    datasets_dir: Path,
    tmp_extract_dir: Path,
) -> list[tuple[Path, str]]:
    """Discover clean Q&A sources inside thiruvalluvar_ai.zip and approved conversational/RAG folders.

    Explicitly skips:
      - duplicate zips (thiruvalluvar_conversational_qa_v1.zip, Thiruvalluvar_Rag_v1.zip, enriched.zip)
      - audio zips (Correct_answer_audio_files.zip, wrong_answer_audio_files.zip)
      - rejected records, duplicate_clusters.jsonl, metadata/report files, scripts, and markdown docs.
    """
    extra: list[tuple[Path, str]] = []

    tai_zip = datasets_dir / "thiruvalluvar_ai.zip"
    if tai_zip.is_file():
        with zipfile.ZipFile(tai_zip, "r") as zf:
            for member in zf.namelist():
                if member.startswith("thiruvalluvar_ai/01_supervised_finetuning/combined/") and member.endswith(".jsonl"):
                    zf.extract(member, tmp_extract_dir)
                    extracted = tmp_extract_dir / member
                    extra.append((extracted, f"thiruvalluvar_ai.zip:{extracted.name}"))

    conv_dir = datasets_dir / "thiruvalluvar_conversational_qa_v1"
    for fname in ("standalone_qa.jsonl", "conversations.jsonl"):
        fp = conv_dir / fname
        if fp.is_file():
            extra.append((fp, f"thiruvalluvar_conversational_qa_v1/{fname}"))

    rag_shards_dir = datasets_dir / "Thiruvalluvar_Rag_v1" / "dataset_workbench" / "shards"
    for fname in ("pilot_standalone_qa.jsonl", "pilot_conversations.jsonl"):
        fp = rag_shards_dir / fname
        if fp.is_file():
            extra.append((fp, f"Thiruvalluvar_Rag_v1/{fname}"))

    return extra


def build_unified_dataset(
    *,
    datasets_dir: Path | None,
    extra_qa_json: list[Path],
    db_path: Path | None,
    kb_path: Path | None,
    out_dir: Path,
    max_per_json: int | None = None,
    db_upsample: int = 2,
    kb_upsample: int = 3,
    val_ratio: float = 0.02,
    seed: int = 42,
    include_boundary: bool = True,
    include_v2_sources: bool = False,
) -> dict[str, Any]:
    """Build deduplicated, leak-free train.jsonl, val.jsonl, and dataset_stats.json."""
    stats: Counter[str] = Counter()
    all_records: list[dict[str, Any]] = []

    dataset_files: list[Path] = []
    if datasets_dir is not None and datasets_dir.exists():
        discovered = sorted(
            [
                p
                for p in datasets_dir.iterdir()
                if p.is_file() and p.suffix.casefold() in (".json", ".jsonl")
            ],
            key=lambda p: p.name,
        )
        dataset_files.extend(discovered)

    seen_paths = {p.resolve() for p in dataset_files}
    for extra in extra_qa_json:
        resolved = extra.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"--extra-qa-json file not found: {extra}")
        if resolved not in seen_paths:
            dataset_files.append(extra)
            seen_paths.add(resolved)

    if dataset_files:
        all_records.extend(
            load_json_datasets(
                dataset_files,
                max_per_json=max_per_json,
                seed=seed,
                stats=stats,
            )
        )

    v2_sources_logged: list[str] = []
    if include_v2_sources and datasets_dir is not None and datasets_dir.exists():
        with tempfile.TemporaryDirectory(prefix="kural_v2_extract_") as tmp_dir_str:
            v2_items = _collect_v2_subsources(datasets_dir, Path(tmp_dir_str))
            for idx, (src_path, label) in enumerate(v2_items):
                v2_sources_logged.append(label)
                raw_rows = _load_json_or_jsonl(src_path)
                stats[f"raw:{label}"] = len(raw_rows)
                if max_per_json is not None and max_per_json > 0:
                    raw_rows = _stratified_subsample(raw_rows, max_per_json, seed + 500 + idx * 97)
                for row in raw_rows:
                    parsed = _parse_qa_row(row, label, stats)
                    all_records.extend(parsed)
                    stats[f"accepted:{label}"] += len(parsed)

    if db_path is not None:
        all_records.extend(load_sqlite_kural_records(db_path, stats))

    if kb_path is not None:
        all_records.extend(load_knowledge_base_records(kb_path, stats))

    if include_boundary:
        b_rows = generate_boundary_examples()
        stats["accepted:curated_boundary"] = len(b_rows)
        all_records.extend(b_rows)

    unique_records, dup_count = _deduplicate_records(all_records)
    train_base, train_rows, val_rows = _split_and_upsample(
        unique_records,
        db_upsample=db_upsample,
        kb_upsample=kb_upsample,
        val_ratio=val_ratio,
        seed=seed,
    )
    _write_split_and_zip(train_rows, val_rows, out_dir)
    split_stats = _split_summary_dict(train_base, train_rows, val_rows)

    summary = {
        "input_files": [str(p) for p in dataset_files] + v2_sources_logged,
        "db_path": str(db_path) if db_path else None,
        "kb_path": str(kb_path) if kb_path else None,
        "max_per_json": max_per_json,
        "db_upsample_train": db_upsample,
        "kb_upsample_train": kb_upsample,
        "val_ratio": val_ratio,
        "seed": seed,
        "total_collected_before_dedup": len(all_records),
        "duplicates_removed": dup_count,
        "unique_records": len(unique_records),
        **split_stats,
        "ingestion_counters": dict(sorted(stats.items())),
    }

    stats_path = out_dir / "dataset_stats.json"
    with stats_path.open("w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2, ensure_ascii=False)

    return summary

def _deduplicate_records(all_records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Global deduplication before train/val split; prefers canonical/explicit-age records."""
    unique_records: list[dict[str, Any]] = []
    seen_exact: dict[str, int] = {}
    seen_content: dict[str, int] = {}
    dup_count = 0
    for rec in all_records:
        is_explicit = bool(rec["meta"].pop("_explicit_age", True))
        src = rec["meta"].get("source")
        is_canonical_src = src in ("sqlite_db", "knowledge_base")
        exact_k, content_k = _exact_and_content_keys(rec)

        if exact_k in seen_exact:
            dup_count += 1
            prev_i = seen_exact[exact_k]
            prev_rec = unique_records[prev_i]
            if is_canonical_src and prev_rec["meta"].get("source") not in ("sqlite_db", "knowledge_base"):
                rec["meta"]["_was_explicit"] = True
                unique_records[prev_i] = rec
            continue

        if not is_canonical_src and content_k in seen_content:
            dup_count += 1
            prev_i = seen_content[content_k]
            prev_rec = unique_records[prev_i]
            if (
                prev_rec["meta"].get("source") not in ("sqlite_db", "knowledge_base")
                and is_explicit
                and not prev_rec["meta"].get("_was_explicit", True)
            ):
                old_exact_k, _ = _exact_and_content_keys(prev_rec)
                seen_exact.pop(old_exact_k, None)
                rec["meta"]["_was_explicit"] = True
                unique_records[prev_i] = rec
                seen_exact[exact_k] = prev_i
            continue

        rec["meta"]["_was_explicit"] = is_explicit
        idx = len(unique_records)
        unique_records.append(rec)
        seen_exact[exact_k] = idx
        seen_content.setdefault(content_k, idx)

    for rec in unique_records:
        rec["meta"].pop("_was_explicit", None)

    return unique_records, dup_count


def _split_and_upsample(
    unique_records: list[dict[str, Any]],
    *,
    db_upsample: int,
    kb_upsample: int,
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified split across (source_bucket, language, age_group) with train-only upsampling."""
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in unique_records:
        m = rec["meta"]
        src_bucket = (
            "sqlite_db"
            if m["source"] == "sqlite_db"
            else ("knowledge_base" if m["source"] == "knowledge_base" else "qa")
        )
        buckets[(src_bucket, m["language"], m["age_group"])].append(rec)

    rng = random.Random(seed)
    train_base: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    for bkey in sorted(buckets.keys()):
        bucket = buckets[bkey]
        rng.shuffle(bucket)
        if val_ratio <= 0.0 or len(bucket) < 2:
            val_n = 0
        else:
            val_n = int(round(len(bucket) * val_ratio))
            if val_n == 0 and len(bucket) >= 10:
                val_n = 1
            val_n = min(val_n, len(bucket) - 1)
        val_rows.extend(bucket[:val_n])
        train_base.extend(bucket[val_n:])

    train_rows: list[dict[str, Any]] = []
    for rec in train_base:
        src = rec["meta"]["source"]
        if src == "sqlite_db":
            copies = max(1, db_upsample)
        elif src == "knowledge_base":
            copies = max(1, kb_upsample)
        else:
            copies = 1
        train_rows.extend([rec] * copies)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    return train_base, train_rows, val_rows


def _estimate_packed_tokens(records: list[dict[str, Any]], max_seq_length: int = 1024) -> dict[str, int]:
    """Estimate Qwen3.5 ChatML token count and packed sequence count at max_seq_length."""
    total_tokens = 0
    for rec in records:
        text = "".join(str(m.get("content") or "") for m in rec["messages"])
        tamil_chars = len(_TAMIL_SCRIPT_RE.findall(text))
        other_chars = max(0, len(text) - tamil_chars)
        # Qwen3.5 BPE: ~0.65 tok/Tamil char, ~0.25 tok/Latin char, +24 ChatML framing tokens
        total_tokens += int(tamil_chars * 0.65 + other_chars * 0.25) + 24
    return {
        "estimated_tokens": total_tokens,
        f"estimated_packed_sequences_{max_seq_length}": math.ceil(total_tokens / max_seq_length) if total_tokens else 0,
    }


def _write_split_and_zip(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    out_dir: Path,
    zip_path: Path | None = None,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"

    with train_path.open("w", encoding="utf-8") as tf:
        for r in train_rows:
            tf.write(json.dumps(r, ensure_ascii=False) + "\n")

    with val_path.open("w", encoding="utf-8") as vf:
        for r in val_rows:
            vf.write(json.dumps(r, ensure_ascii=False) + "\n")

    if zip_path is not None:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.write(train_path, arcname="train.jsonl")
            zf.write(val_path, arcname="val.jsonl")

    return train_path, val_path


def _split_summary_dict(
    train_base: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    by_lang = Counter(r["meta"]["language"] for r in train_rows)
    by_age = Counter(r["meta"]["age_group"] for r in train_rows)
    by_source = Counter(r["meta"]["source"] for r in train_rows)
    by_status = Counter(r["meta"]["status"] for r in train_rows)
    val_by_lang = Counter(r["meta"]["language"] for r in val_rows)
    val_by_age = Counter(r["meta"]["age_group"] for r in val_rows)
    total_train = max(1, len(train_rows))
    ta_pct = round(100.0 * by_lang.get(LANG_TAMIL, 0) / total_train, 2)
    en_pct = round(100.0 * by_lang.get(LANG_ENGLISH, 0) / total_train, 2)
    train_tok = _estimate_packed_tokens(train_rows, 1024)
    val_tok = _estimate_packed_tokens(val_rows, 1024)
    return {
        "train_base_unique": len(train_base),
        "train_rows_final": len(train_rows),
        "val_rows_final": len(val_rows),
        "recommended_epochs": 1 if len(train_rows) >= 50_000 else 2,
        "language_pct": {"ta": ta_pct, "en": en_pct},
        "train_by_language": dict(sorted(by_lang.items())),
        "train_by_age_group": dict(sorted(by_age.items())),
        "train_by_source": dict(sorted(by_source.items())),
        "train_by_status": dict(sorted(by_status.items())),
        "val_by_language": dict(sorted(val_by_lang.items())),
        "val_by_age_group": dict(sorted(val_by_age.items())),
        "estimated_packed_tokens_1024": train_tok["estimated_tokens"] + val_tok["estimated_tokens"],
        "estimated_train_tokens": train_tok["estimated_tokens"],
        "estimated_val_tokens": val_tok["estimated_tokens"],
        "estimated_train_packed_sequences_1024": train_tok["estimated_packed_sequences_1024"],
    }


def _load_v2_base_records(
    *,
    v2_base_dir: Path | None,
    datasets_dir: Path | None,
    db_path: Path | None,
    kb_path: Path | None,
    seed: int,
    stats: Counter[str],
) -> list[dict[str, Any]]:
    """Load deduplicated v2 base records from prebuilt v2 JSONL or rebuild from sources."""
    if v2_base_dir is not None and (v2_base_dir / "train.jsonl").is_file() and (v2_base_dir / "val.jsonl").is_file():
        loaded: list[dict[str, Any]] = []
        for fname in ("train.jsonl", "val.jsonl"):
            for obj in _iter_stream_json_or_jsonl(v2_base_dir / fname):
                meta = obj.get("meta")
                if isinstance(meta, dict):
                    meta["_explicit_age"] = True
                loaded.append(obj)
        unique_v2, _ = _deduplicate_records(loaded)
        stats["v2_base:loaded_unique"] = len(unique_v2)
        return unique_v2

    all_records: list[dict[str, Any]] = []
    dataset_files: list[Path] = []
    if datasets_dir is not None and datasets_dir.exists():
        dataset_files = sorted(
            [p for p in datasets_dir.iterdir() if p.is_file() and p.suffix.casefold() in (".json", ".jsonl")],
            key=lambda p: p.name,
        )
    if dataset_files:
        all_records.extend(load_json_datasets(dataset_files, max_per_json=None, seed=seed, stats=stats))
    if datasets_dir is not None and datasets_dir.exists():
        with tempfile.TemporaryDirectory(prefix="kural_v2_extract_") as tmp_dir_str:
            for src_path, label in _collect_v2_subsources(datasets_dir, Path(tmp_dir_str)):
                raw_rows = _load_json_or_jsonl(src_path)
                stats[f"raw:{label}"] = len(raw_rows)
                for row in raw_rows:
                    parsed = _parse_qa_row(row, label, stats)
                    all_records.extend(parsed)
                    stats[f"accepted:{label}"] += len(parsed)
    if db_path is not None:
        all_records.extend(load_sqlite_kural_records(db_path, stats))
    if kb_path is not None:
        all_records.extend(load_knowledge_base_records(kb_path, stats))
    b_rows = generate_boundary_examples()
    stats["accepted:curated_boundary"] = len(b_rows)
    all_records.extend(b_rows)
    unique_v2, _ = _deduplicate_records(all_records)
    stats["v2_base:rebuilt_unique"] = len(unique_v2)
    return unique_v2


def _select_delta_replay(
    v2_unique: list[dict[str, Any]],
    *,
    f1_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Select ~30-40% balanced replay from v2 (DB, KB, boundary, English QA, Tamil Kids QA)."""
    rng = random.Random(seed + 303)
    canonical: list[dict[str, Any]] = []
    en_qa_by_age: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ta_kids_qa: list[dict[str, Any]] = []

    for rec in v2_unique:
        meta = rec["meta"]
        src = meta.get("source")
        if src in ("sqlite_db", "knowledge_base", "curated_boundary"):
            canonical.append(rec)
        elif meta.get("language") == LANG_ENGLISH:
            en_qa_by_age[meta.get("age_group", AGE_ADULT)].append(rec)
        elif meta.get("language") == LANG_TAMIL and meta.get("age_group") == AGE_KIDS:
            ta_kids_qa.append(rec)

    # Target replay total ~ 33-36% of (f1_count + replay_total), i.e. ~0.50 * f1_count
    target_replay = max(10_000, int(round(f1_count * 0.50)))
    remaining_budget = max(0, target_replay - len(canonical))

    # Reserve ~20% of remaining budget for Tamil Kids QA (if available) and ~80% for English QA
    ta_kids_quota = min(len(ta_kids_qa), max(2_000, int(remaining_budget * 0.20)))
    rng.shuffle(ta_kids_qa)
    picked_ta_kids = ta_kids_qa[:ta_kids_quota]

    en_quota = max(0, remaining_budget - len(picked_ta_kids))
    en_total = sum(len(v) for v in en_qa_by_age.values())
    picked_en: list[dict[str, Any]] = []
    if en_total > 0 and en_quota > 0:
        for age in sorted(en_qa_by_age.keys()):
            bucket = list(en_qa_by_age[age])
            rng.shuffle(bucket)
            share = min(len(bucket), max(1, int(round(en_quota * (len(bucket) / en_total)))))
            picked_en.extend(bucket[:share])
        if len(picked_en) > en_quota:
            rng.shuffle(picked_en)
            picked_en = picked_en[:en_quota]

    return canonical + picked_en + picked_ta_kids


def build_v3_datasets(
    *,
    tamil_f1_path: Path,
    v2_base_dir: Path | None,
    datasets_dir: Path | None,
    db_path: Path | None,
    kb_path: Path | None,
    out_dir: Path,
    db_upsample: int = 2,
    kb_upsample: int = 3,
    val_ratio: float = 0.02,
    seed: int = 42,
    max_tamil_ratio: float | None = None,
) -> dict[str, Any]:
    """Stream tamil_f_1.json and build both full v3 and fast-continued-training delta v3 bundles."""
    if not tamil_f1_path.is_file():
        raise FileNotFoundError(f"tamil_f_1.json not found: {tamil_f1_path}")

    stats: Counter[str] = Counter()
    v2_unique = _load_v2_base_records(
        v2_base_dir=v2_base_dir,
        datasets_dir=datasets_dir,
        db_path=db_path,
        kb_path=kb_path,
        seed=seed,
        stats=stats,
    )

    v2_exact_keys: set[str] = set()
    v2_content_keys: set[str] = set()
    for rec in v2_unique:
        ek, ck = _exact_and_content_keys(rec)
        v2_exact_keys.add(ek)
        v2_content_keys.add(ck)

    f1_raw_rows = 0
    f1_accepted = 0
    f1_internal_dups = 0
    f1_overlap_v2 = 0
    f1_seen_exact: set[str] = set()
    f1_seen_content: set[str] = set()
    f1_brand_new_unique: list[dict[str, Any]] = []

    for row in _iter_stream_json_or_jsonl(tamil_f1_path):
        f1_raw_rows += 1
        parsed = _parse_qa_row(row, tamil_f1_path.name, stats)
        f1_accepted += len(parsed)
        for rec in parsed:
            rec["meta"].pop("_explicit_age", None)
            ek, ck = _exact_and_content_keys(rec)
            if ek in v2_exact_keys or ck in v2_content_keys:
                f1_overlap_v2 += 1
                continue
            if ek in f1_seen_exact or ck in f1_seen_content:
                f1_internal_dups += 1
                continue
            f1_seen_exact.add(ek)
            f1_seen_content.add(ck)
            f1_brand_new_unique.append(rec)

    f1_skipped = f1_raw_rows - f1_accepted

    # Optional balanced cap if Tamil exceeds max_tamil_ratio
    full_f1_pool = list(f1_brand_new_unique)
    tamil_cap_applied = False
    if max_tamil_ratio is not None and 0.0 < max_tamil_ratio < 1.0:
        v2_en_count = sum(1 for r in v2_unique if r["meta"]["language"] == LANG_ENGLISH)
        v2_ta_count = sum(1 for r in v2_unique if r["meta"]["language"] == LANG_TAMIL)
        max_ta_total = int((max_tamil_ratio / (1.0 - max_tamil_ratio)) * v2_en_count)
        allowed_new_ta = max(0, max_ta_total - v2_ta_count)
        if len(full_f1_pool) > allowed_new_ta:
            rng = random.Random(seed + 77)
            rng.shuffle(full_f1_pool)
            full_f1_pool = full_f1_pool[:allowed_new_ta]
            tamil_cap_applied = True

    # 1. Full v3
    full_unique = v2_unique + full_f1_pool
    full_train_base, full_train_rows, full_val_rows = _split_and_upsample(
        full_unique,
        db_upsample=db_upsample,
        kb_upsample=kb_upsample,
        val_ratio=val_ratio,
        seed=seed,
    )
    full_zip = out_dir / "dataset_bundle_v3.zip"
    _write_split_and_zip(full_train_rows, full_val_rows, out_dir, zip_path=full_zip)
    full_stats = _split_summary_dict(full_train_base, full_train_rows, full_val_rows)

    # 2. Delta v3 (brand-new tamil_f_1 rows + ~30-40% balanced replay)
    replay_rows = _select_delta_replay(v2_unique, f1_count=len(f1_brand_new_unique), seed=seed)
    delta_unique = f1_brand_new_unique + replay_rows
    delta_train_base, delta_train_rows, delta_val_rows = _split_and_upsample(
        delta_unique,
        db_upsample=db_upsample,
        kb_upsample=kb_upsample,
        val_ratio=val_ratio,
        seed=seed,
    )
    delta_dir = out_dir / "delta"
    delta_zip = out_dir / "dataset_bundle_v3_delta.zip"
    _write_split_and_zip(delta_train_rows, delta_val_rows, delta_dir, zip_path=delta_zip)
    delta_stats = _split_summary_dict(delta_train_base, delta_train_rows, delta_val_rows)
    delta_stats["replay_rows_unique"] = len(replay_rows)
    delta_stats["replay_pct_of_unique"] = round(
        100.0 * len(replay_rows) / max(1, len(delta_unique)), 2
    )

    summary = {
        "version": "v3",
        "tamil_f1_path": str(tamil_f1_path),
        "v2_base_unique": len(v2_unique),
        "raw_rows": f1_raw_rows,
        "accepted": f1_accepted,
        "skipped": f1_skipped,
        "duplicates": f1_internal_dups,
        "overlap_with_v2": f1_overlap_v2,
        "brand_new_unique_rows": len(f1_brand_new_unique),
        "tamil_cap_applied": tamil_cap_applied,
        "max_tamil_ratio": max_tamil_ratio,
        "unique_records": len(full_unique),
        "duplicates_removed": f1_internal_dups + f1_overlap_v2,
        **full_stats,
        "full_v3": {
            "zip_path": str(full_zip),
            "zip_bytes": full_zip.stat().st_size,
            "unique_records": len(full_unique),
            **full_stats,
        },
        "delta_v3": {
            "zip_path": str(delta_zip),
            "zip_bytes": delta_zip.stat().st_size,
            "unique_records": len(delta_unique),
            **delta_stats,
        },
        "ingestion_counters": dict(sorted(stats.items())),
    }

    stats_path = out_dir / "dataset_stats.json"
    with stats_path.open("w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2, ensure_ascii=False)

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build unified bilingual Qwen3.5 fine-tuning JSONL for Raspi Thiruvalluvar."
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=DEFAULT_DATASETS_DIR,
        help="Directory containing training *.json / *.jsonl files (default: training_datasets/)",
    )
    parser.add_argument(
        "--extra-qa-json",
        action="append",
        type=Path,
        default=[],
        help="Additional QA JSON/JSONL file(s) to merge (repeatable)",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Read-only Thirukkural SQLite corpus (default: data/thirukkural.db)",
    )
    parser.add_argument(
        "--kb-path",
        type=Path,
        default=DEFAULT_KB_PATH,
        help="Knowledge base JSON file (default: seed_data/knowledge_base.json)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for train.jsonl, val.jsonl, dataset_stats.json",
    )
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--full",
        action="store_true",
        help="Ingest 100%% of rows from all discovered JSON files (default)",
    )
    mode_grp.add_argument(
        "--max-per-json",
        type=int,
        default=None,
        help="Stratified cap per JSON file for fast smoke runs (e.g. 500)",
    )
    parser.add_argument("--db-upsample", type=int, default=2, help="Train upsample factor for sqlite_db rows")
    parser.add_argument("--kb-upsample", type=int, default=3, help="Train upsample factor for knowledge_base rows")
    parser.add_argument("--val-ratio", type=float, default=0.02, help="Validation split fraction (default: 0.02)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--skip-db", action="store_true", help="Skip data/thirukkural.db ingestion")
    parser.add_argument("--skip-kb", action="store_true", help="Skip seed_data/knowledge_base.json ingestion")
    parser.add_argument("--no-boundary", action="store_true", help="Skip curated boundary examples")
    parser.add_argument(
        "--v2",
        action="store_true",
        help="Also extract clean Q&A from thiruvalluvar_ai.zip and approved conversational/RAG folders",
    )
    parser.add_argument(
        "--v3",
        action="store_true",
        help="Build both full v3 and delta v3 bundles by streaming tamil_f_1.json on top of v2",
    )
    parser.add_argument(
        "--stream-tamil-f1",
        type=Path,
        default=None,
        help="Path to large/possibly-truncated tamil_f_1.json for streaming ingestion",
    )
    parser.add_argument(
        "--v2-base-dir",
        type=Path,
        default=REPO_ROOT / "training" / "output" / "v2",
        help="Prebuilt v2 output dir (train.jsonl + val.jsonl) for fast v3 merge (default: training/output/v2)",
    )
    parser.add_argument(
        "--max-tamil-ratio",
        type=float,
        default=None,
        help="Optional cap on Tamil fraction in full v3 (e.g. 0.70)",
    )

    args = parser.parse_args(argv)
    max_per = None if args.full else args.max_per_json

    if args.v3:
        f1_path = args.stream_tamil_f1 or Path("/home/silicondoc/Downloads/tamil_f_1.json")
        out_dir = REPO_ROOT / "training" / "output" / "v3" if args.out_dir == DEFAULT_OUT_DIR else args.out_dir
        summary = build_v3_datasets(
            tamil_f1_path=f1_path,
            v2_base_dir=args.v2_base_dir,
            datasets_dir=args.datasets_dir,
            db_path=None if args.skip_db else args.db_path,
            kb_path=None if args.skip_kb else args.kb_path,
            out_dir=out_dir,
            db_upsample=args.db_upsample,
            kb_upsample=args.kb_upsample,
            val_ratio=args.val_ratio,
            seed=args.seed,
            max_tamil_ratio=args.max_tamil_ratio,
        )
        print(
            f"[build_dataset:v3] raw={summary['raw_rows']} accepted={summary['accepted']} "
            f"skipped={summary['skipped']} internal_dups={summary['duplicates']} "
            f"overlap_v2={summary['overlap_with_v2']} brand_new={summary['brand_new_unique_rows']}"
        )
        print(
            f"[build_dataset:v3-full] train={summary['full_v3']['train_rows_final']} "
            f"val={summary['full_v3']['val_rows_final']} lang_pct={summary['full_v3']['language_pct']} "
            f"zip={summary['full_v3']['zip_path']}"
        )
        print(
            f"[build_dataset:v3-delta] train={summary['delta_v3']['train_rows_final']} "
            f"val={summary['delta_v3']['val_rows_final']} lang_pct={summary['delta_v3']['language_pct']} "
            f"replay_pct={summary['delta_v3']['replay_pct_of_unique']}% zip={summary['delta_v3']['zip_path']}"
        )
        return 0

    extra_qa = list(args.extra_qa_json)
    if args.stream_tamil_f1 is not None and args.stream_tamil_f1 not in extra_qa:
        extra_qa.append(args.stream_tamil_f1)

    summary = build_unified_dataset(
        datasets_dir=args.datasets_dir,
        extra_qa_json=extra_qa,
        db_path=None if args.skip_db else args.db_path,
        kb_path=None if args.skip_kb else args.kb_path,
        out_dir=args.out_dir,
        max_per_json=max_per,
        db_upsample=args.db_upsample,
        kb_upsample=args.kb_upsample,
        val_ratio=args.val_ratio,
        seed=args.seed,
        include_boundary=not args.no_boundary,
        include_v2_sources=args.v2,
    )

    print(
        f"[build_dataset] train={summary['train_rows_final']} "
        f"val={summary['val_rows_final']} "
        f"(unique={summary['unique_records']}, dups_removed={summary['duplicates_removed']}, "
        f"recommended_epochs={summary['recommended_epochs']})"
    )
    print(f"[build_dataset] train_by_language={summary['train_by_language']}")
    print(f"[build_dataset] train_by_age_group={summary['train_by_age_group']}")
    print(f"[build_dataset] wrote {args.out_dir / 'train.jsonl'} & {args.out_dir / 'val.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
