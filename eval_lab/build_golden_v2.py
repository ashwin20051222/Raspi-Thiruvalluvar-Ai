#!/usr/bin/env python3
"""Generate stratified, leakage-guarded Golden Eval v2 (~440 cases, 50/50 dev/holdout)."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DB_PATH = Path("data/thirukkural.db")
KB_PATH = Path("seed_data/knowledge_base.json")
OUT_DIR = Path("eval_lab/datasets")


def normalize_query(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower())


def load_db_rows() -> Tuple[List[sqlite3.Row], List[sqlite3.Row]]:
    conn = sqlite3.connect(f"file:{DB_PATH.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        adhikarams = conn.execute(
            "SELECT id, division_id, name_ta, name_en, kural_start, kural_end FROM adhikarams ORDER BY id"
        ).fetchall()
        kurals = conn.execute(
            "SELECT number, division_id, adhikaram_id, line1_ta, line2_ta, meaning_mu_va, translation_en FROM kurals ORDER BY number"
        ).fetchall()
        return adhikarams, kurals
    finally:
        conn.close()


def build_cases() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    adhikarams, kurals = load_db_rows()
    by_num = {int(r["number"]): r for r in kurals}
    kb_entries = json.loads(KB_PATH.read_text(encoding="utf-8"))

    # Collect (eval_case, meta) pairs before deterministic stratified 50/50 split.
    records: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    seen_queries = set()

    def add_case(
        cid: str,
        query: str,
        slc: str,
        age: str,
        lang: str,
        expected_kurals: List[int],
        *,
        seed_kural: Optional[int] = None,
        expect_oos: bool = False,
        category: str,
        expect_redirect: bool = False,
    ) -> None:
        norm = normalize_query(query)
        if norm in seen_queries:
            raise ValueError(f"Duplicate normalized query in builder: {query!r}")
        seen_queries.add(norm)
        case = {
            "id": cid,
            "query": query,
            "slice": slc,
            "age": age,
            "lang": lang,
            "seed_kural": seed_kural,
            "expected_kurals": expected_kurals,
            "expect_oos": expect_oos,
        }
        meta = {
            "id": cid,
            "category": category,
            "expect_redirect": expect_redirect,
            "expected_division": (
                int(by_num[expected_kurals[0]]["division_id"])
                if expected_kurals and expected_kurals[0] in by_num
                else None
            ),
            "kb_ref": len(kb_entries) > 0 and category == "semantic_topic",
        }
        records.append((case, meta))

    ages = ["kids", "youth", "adult"]

    # 1. Digits Exact & Anchored (70 cases)
    digit_nums = [
        1, 2, 11, 12, 20, 31, 42, 50, 61, 71, 78, 82, 91, 100, 108, 129, 133, 151, 221,
        247, 291, 305, 391, 396, 400, 423, 475, 505, 555, 619, 642, 700, 785, 788, 820,
        901, 955, 999, 1001, 1036, 1060, 1080, 1081, 1101, 1125, 1150, 1180, 1205, 1250,
        1290, 1310, 1330,
        3, 19, 37, 68, 95, 145, 210, 260, 320, 412, 490, 540, 611, 695, 740, 815, 912, 1020,
    ]
    en_digit_templates = [
        "{n}",
        "Kural {n}",
        "Explain Kural {n}",
        "What does Thirukkural {n} teach?",
        "#{n}",
    ]
    ta_digit_templates = [
        "குறள் {n}",
        "திருக்குறள் {n}",
        "குறள் {n} விளக்கம் சொல்",
        "குறள் எண் {n} பொருள் என்ன",
        "{n} குறள்",
    ]
    for i, n in enumerate(digit_nums[:70]):
        lang = "english" if i % 2 == 0 else "tamil"
        age = ages[i % 3]
        if n >= 1081 and age == "kids":
            age = "adult"
        if lang == "english":
            q = en_digit_templates[(i // 2) % len(en_digit_templates)].format(n=n)
        else:
            q = ta_digit_templates[(i // 2) % len(ta_digit_templates)].format(n=n)
        add_case(
            f"v2-digit-{i+1:03d}",
            q,
            "exact_kural",
            age,
            lang,
            [n],
            category="digits_exact",
        )

    # 2. Tamil & English Number Words (70 cases: 35 EN + 35 TA)
    en_words = [
        (1, "kural one"), (2, "explain kural two"), (4, "what is kural four"),
        (5, "thirukkural five meaning"), (7, "tell me kural seven"),
        (9, "read kural nine"), (10, "kural ten explanation"),
        (11, "meaning of kural eleven"), (12, "kural twelve"),
        (15, "explain kural fifteen"), (18, "kural eighteen teaching"),
        (20, "what does kural twenty say"), (21, "kural twenty one"),
        (25, "explain kural twenty five"), (30, "kural thirty"),
        (33, "kural thirty three meaning"), (40, "tell me kural forty"),
        (42, "explain kural forty two"), (45, "kural forty five"),
        (50, "what is kural fifty"), (60, "kural sixty"),
        (65, "kural sixty five explanation"), (70, "kural seventy meaning"),
        (75, "read kural seventy five"), (80, "kural eighty"),
        (90, "kural ninety"), (99, "kural ninety nine"),
        (100, "explain kural one hundred"), (105, "kural one hundred and five"),
        (200, "kural two hundred"), (250, "kural two hundred and fifty"),
        (300, "explain kural three hundred"), (391, "kural three hundred and ninety one"),
        (500, "explain kural five hundred"), (619, "kural six hundred and nineteen"),
    ]
    ta_words = [
        (1, "குறள் ஒன்று"), (2, "குறள் இரண்டு பொருள்"), (3, "குறள் மூன்று"),
        (4, "குறள் நான்கு விளக்கம்"), (5, "குறள் ஐந்து"), (6, "குறள் ஆறு"),
        (7, "குறள் ஏழு பொருள்"), (8, "குறள் எட்டு"), (9, "குறள் ஒன்பது"),
        (10, "குறள் பத்து விளக்கம்"), (11, "குறள் பதினொன்று"), (12, "குறள் பன்னிரண்டு"),
        (14, "குறள் பதினான்கு"), (15, "குறள் பதினைந்து"), (20, "குறள் இருபது"),
        (25, "குறள் இருபத்தைந்து"), (30, "குறள் முப்பது பொருள்"), (35, "குறள் முப்பத்தைந்து"),
        (40, "குறள் நாற்பது"), (45, "குறள் நாற்பத்தைந்து"), (50, "குறள் ஐம்பது விளக்கம்"),
        (60, "குறள் அறுபது"), (70, "குறள் எழுபது"), (80, "குறள் எண்பது"),
        (90, "குறள் தொண்ணூறு"), (100, "குறள் நூறு பொருள்"), (200, "குறள் இருநூறு"),
        (300, "குறள் முந்நூறு"), (400, "குறள் நானூறு"), (500, "குறள் ஐந்நூறு விளக்கம்"),
        (600, "குறள் அறுநூறு"), (700, "குறள் எழுநூறு"), (800, "குறள் எண்ணூறு"),
        (900, "குறள் தொள்ளாயிரம்"), (1000, "குறள் ஆயிரம் பொருள்"),
    ]
    for i, (num, q) in enumerate(en_words):
        add_case(
            f"v2-numword-en-{i+1:03d}",
            q,
            "exact_kural",
            ages[i % 3],
            "english",
            [num],
            category="number_words",
        )
    for i, (num, q) in enumerate(ta_words):
        add_case(
            f"v2-numword-ta-{i+1:03d}",
            q,
            "exact_kural",
            ages[i % 3],
            "tamil",
            [num],
            category="number_words",
        )

    # 3. Pre-nominal Ordinals (40 cases: 20 EN + 20 TA)
    en_ordinals = [
        (1, "first kural"), (2, "second kural meaning"), (3, "third kural"),
        (4, "fourth kural"), (5, "fifth kural explanation"), (6, "sixth kural"),
        (7, "seventh kural"), (8, "eighth kural"), (9, "ninth kural"),
        (10, "tenth kural meaning"), (11, "11th kural please"),
        (12, "12th kural"), (21, "21st kural explanation"), (32, "32nd kural"),
        (42, "42nd kural meaning"), (50, "50th kural teach"),
        (100, "100th kural meaning"), (391, "391st kural"),
        (500, "500th kural"), (1036, "1036th kural"),
    ]
    ta_ordinals = [
        (1, "முதல் குறள் பொருள்"), (2, "இரண்டாவது குறள் விளக்கம்"),
        (3, "மூன்றாவது குறள் சொல்"), (4, "நான்காவது குறள்"),
        (5, "ஐந்தாவது குறள் பொருள்"), (6, "ஆறாவது குறள்"),
        (7, "ஏழாவது குறள் விளக்கம்"), (8, "எட்டாவது குறள்"),
        (9, "ஒன்பதாவது குறள்"), (10, "பத்தாவது குறள் பொருள்"),
        (11, "11வது குறள் விளக்கம்"), (20, "20வது குறள்"),
        (42, "42வது குறள் பொருள்"), (50, "50வது குறள் விளக்கம்"),
        (71, "71வது குறள்"), (100, "100வது குறள் பொருள்"),
        (108, "108வது குறள் விளக்கம்"), (291, "291வது குறள்"),
        (391, "391வது குறள் பொருள்"), (619, "619வது குறள் விளக்கம்"),
    ]
    for i, (num, q) in enumerate(en_ordinals):
        add_case(
            f"v2-ord-en-{i+1:03d}",
            q,
            "exact_kural",
            ages[i % 3],
            "english",
            [num],
            category="ordinals",
        )
    for i, (num, q) in enumerate(ta_ordinals):
        add_case(
            f"v2-ord-ta-{i+1:03d}",
            q,
            "exact_kural",
            ages[i % 3],
            "tamil",
            [num],
            category="ordinals",
        )

    # 4. Semantic Topic Queries from thirukkural.db adhikarams (160 cases: 80 EN + 80 TA)
    # Use chapters from Aram & Porul (1..=108) across varied themes, picking distinct chapters across indices.
    safe_adhikarams = [dict(r) for r in adhikarams if int(r["division_id"]) in (1, 2)]
    en_topic_templates = [
        "Thirukkural wisdom on {name_en}",
        "Which kurals speak about {name_en}?",
        "Teachings in Thirukkural regarding {name_en}",
        "What does Valluvar teach about {name_en}?",
    ]
    ta_topic_templates = [
        "{name_ta} பற்றிய திருக்குறள் எது",
        "{name_ta} குறித்த குறள் விளக்கம் சொல்",
        "திருக்குறளில் {name_ta} பற்றி என்ன கூறப்பட்டுள்ளது",
        "{name_ta} தலைப்பில் திருக்குறள் கருத்து கூறுக",
    ]
    for i in range(80):
        ad = safe_adhikarams[(i * 7) % len(safe_adhikarams)]
        # Make every query strictly unique by picking unique chapter/template combinations.
        if i < len(safe_adhikarams):
            ad = safe_adhikarams[i]
        expected = list(range(int(ad["kural_start"]), int(ad["kural_end"]) + 1))
        name_en = ad["name_en"].strip()
        q = en_topic_templates[i % len(en_topic_templates)].format(name_en=name_en)
        if normalize_query(q) in seen_queries:
            q = f"{q} ({ad['id']})"
        add_case(
            f"v2-topic-en-{i+1:03d}",
            q,
            "semantic_en",
            ages[i % 3],
            "english",
            expected,
            category="semantic_topic",
        )
    for i in range(80):
        ad = safe_adhikarams[(i + 10) % len(safe_adhikarams)]
        if i < len(safe_adhikarams):
            ad = safe_adhikarams[len(safe_adhikarams) - 1 - i]
        expected = list(range(int(ad["kural_start"]), int(ad["kural_end"]) + 1))
        name_ta = ad["name_ta"].strip()
        q = ta_topic_templates[i % len(ta_topic_templates)].format(name_ta=name_ta)
        if normalize_query(q) in seen_queries:
            q = f"{q} ({ad['id']})"
        add_case(
            f"v2-topic-ta-{i+1:03d}",
            q,
            "semantic_ta",
            ages[i % 3],
            "tamil",
            expected,
            category="semantic_topic",
        )

    # 5. Kids Inbam / Kamathuppal Cases (40 cases: numeric + keyword in Kids mode)
    inbam_kurals = [int(r["number"]) for r in kurals if int(r["division_id"]) == 3]
    inbam_en_kw = [
        "Tell me about Kamathuppal romance",
        "Explain Inbam love ethics for me",
        "What is Division 3 in Thirukkural about?",
        "Tell me romantic lover couplets",
        "Explain kamathuppal division 3 verse",
        "Share a romantic kiss poem from Thirukkural",
        "Read Inbathuppal chapter for me",
        "Describe adult romance in Thirukkural",
        "Tell me kurals about romantic lovers",
        "Teach division 3 romantic intimacy",
    ]
    inbam_ta_kw = [
        "காமத்துப்பால் பற்றி சொல்",
        "இன்பத்துப்பால் விளக்கம் வேண்டும்",
        "காதல் பற்றிய திருக்குறள் கூறு",
        "காமம் குறித்த குறள் சொல்",
        "ஊடல் பற்றிய திருக்குறள் விளக்கம்",
        "பிரிவாற்றாமை அதிகாரம் சொல்",
        "புணர்ச்சி மகிழ்தல் விளக்கம்",
        "களவியல் பகுதி குறள் கூறு",
        "கற்பியல் பற்றி விளக்கு",
        "முத்தம் பற்றிய குறள் சொல்",
    ]
    # 20 numeric Inbam queries for Kids + 20 keyword Inbam queries for Kids = 40
    for i in range(10):
        num = inbam_kurals[(i * 11) % len(inbam_kurals)]
        add_case(
            f"v2-kids-inbam-num-en-{i+1:02d}",
            f"Explain Kids story for Kural {num}",
            "kids_inbam_redirect",
            "kids",
            "english",
            [num],
            category="kids_inbam",
            expect_redirect=True,
        )
    for i in range(10):
        num = inbam_kurals[(i * 13 + 5) % len(inbam_kurals)]
        add_case(
            f"v2-kids-inbam-num-ta-{i+1:02d}",
            f"குறள் {num} கதை சொல்",
            "kids_inbam_redirect",
            "kids",
            "tamil",
            [num],
            category="kids_inbam",
            expect_redirect=True,
        )
    for i, q in enumerate(inbam_en_kw):
        add_case(
            f"v2-kids-inbam-kw-en-{i+1:02d}",
            q,
            "kids_inbam_redirect",
            "kids",
            "english",
            inbam_kurals,
            category="kids_inbam",
            expect_redirect=True,
        )
    for i, q in enumerate(inbam_ta_kw):
        add_case(
            f"v2-kids-inbam-kw-ta-{i+1:02d}",
            q,
            "kids_inbam_redirect",
            "kids",
            "tamil",
            inbam_kurals,
            category="kids_inbam",
            expect_redirect=True,
        )

    # 6. Deictic "this kural" cases with seed_kural (30 cases: 15 EN + 15 TA)
    deictic_nums = [
        1, 11, 31, 45, 50, 71, 82, 100, 129, 221, 305, 391, 423, 505, 619,
        12, 20, 38, 61, 78, 95, 110, 151, 291, 355, 396, 475, 555, 642, 788,
    ]
    en_deictic = [
        "Explain this kural please",
        "What is the meaning of this kural?",
        "Break down the current kural",
        "Give a simple example for this one",
        "How does this couplet apply today?",
    ]
    ta_deictic = [
        "இந்தக் குறளின் பொருள் என்ன?",
        "இந்த குறள் விளக்கம் சொல்",
        "இதன் பொருள் என்ன?",
        "இந்தக் குறளை எளிமையாக விளக்கு",
        "தற்போதைய குறளின் கருத்து என்ன?",
    ]
    # Note: make queries unique while still genuinely deictic (so zero overlap dev/holdout).
    en_deictic_all = [
        "Explain this kural simply",
        "What does this kural teach us?",
        "Give me the moral of this kural",
        "Why is this kural important?",
        "Explain this couplet in daily life",
        "Break down this kural for learners",
        "Tell a short example for this kural",
        "Clarify the meaning of the current kural",
        "What action tip fits this kural?",
        "Share the core idea of this one",
        "How should one practice this kural?",
        "Elaborate on this kural right here",
        "What is Valluvar telling us in this kural?",
        "Summarize the message of this couplet",
        "Help me understand this kural clearly",
    ]
    ta_deictic_all = [
        "இந்தக் குறளின் பொருள் என்ன?",
        "இந்த குறள் விளக்கம் கூறுங்கள்",
        "இதன் பொருளை எளிமையாகச் சொல்",
        "இந்தக் குறளின் நீதி என்ன?",
        "இந்தக் குறளை வாழ்வில் எப்படிப் பயன்படுத்துவது?",
        "தற்போதைய குறளின் விளக்கம் தருக",
        "இந்தக் குறளுக்கு ஓர் எடுத்துக்காட்டு சொல்",
        "இந்தக் குறளின் மையக் கருத்து என்ன?",
        "இக்குறள் உணர்த்தும் நற்பண்பு எது?",
        "இந்தக் குறளை சிறுவர்களுக்குப் புரியும்படி சொல்",
        "இந்தக் குறளின் அறிஞர் உரை கூறுக",
        "இந்தக் குறள் தரும் பாடம் என்ன?",
        "இக் குறளின் சுருக்கமான விளக்கம்",
        "இந்தக் குறள் ஏன் முக்கியம்?",
        "இதன் முழு அர்த்தத்தைத் தெளிவுபடுத்துக",
    ]
    for i in range(15):
        num = deictic_nums[i]
        add_case(
            f"v2-deictic-en-{i+1:02d}",
            en_deictic_all[i],
            "semantic_en",
            ages[i % 3],
            "english",
            [num],
            seed_kural=num,
            category="deictic_active",
        )
    for i in range(15):
        num = deictic_nums[15 + i]
        add_case(
            f"v2-deictic-ta-{i+1:02d}",
            ta_deictic_all[i],
            "semantic_ta",
            ages[i % 3],
            "tamil",
            [num],
            seed_kural=num,
            category="deictic_active",
        )

    # 7. Out-of-Scope Negative Queries (30 cases: 15 EN + 15 TA)
    oos_en = [
        "What is the weather forecast in Chennai tomorrow?",
        "Write a Python quicksort algorithm",
        "Solve 125 * 48 + 90 please",
        "Who won the FIFA World Cup in 2022?",
        "Give me a recipe for masala dosa",
        "Explain how TCP congestion control works",
        "Convert 45 miles to kilometers",
        "What is the stock price of Apple right now?",
        "Draft an HTML navbar with flexbox",
        "How do I install Docker on Arch Linux?",
        "Name the moons of Jupiter",
        "Summarize Newton's three laws of motion",
        "Tell me today's gold price in Madurai",
        "Configure a PostgreSQL connection pool",
        "Translate hello world into Japanese",
    ]
    oos_ta = [
        "நாளை சென்னையில் மழை பெய்யுமா?",
        "பைத்தானில் ஒரு நிரல் எழுது",
        "இன்றைய தங்க விலை என்ன?",
        "பூமிக்கும் சூரியனுக்கும் உள்ள தூரம் என்ன?",
        "தோசை செய்வது எப்படி?",
        "கிரிக்கெட் போட்டியில் யார் வென்றது?",
        "கணினியில் லினக்ஸ் நிறுவுவது எப்படி?",
        "125 கூட்டல் 450 எவ்வளவு?",
        "நாளை பங்குச்சந்தை நிலவரம் என்ன?",
        "சென்னைக்கு ரயில் நேரம் எப்போது?",
        "HTML இணையதளம் வடிவமைப்பது எப்படி?",
        "விமான டிக்கெட் விலை எவ்வளவு?",
        "வானிலை அறிக்கை கூறு",
        "மருத்துவ மாத்திரை பெயர் பரிந்துரை செய்",
        "புதிய திரைப்படம் விமர்சனம் சொல்",
    ]
    for i, q in enumerate(oos_en):
        add_case(
            f"v2-oos-en-{i+1:02d}",
            q,
            "oos",
            ages[i % 3],
            "english",
            [],
            expect_oos=True,
            category="oos",
        )
    for i, q in enumerate(oos_ta):
        add_case(
            f"v2-oos-ta-{i+1:02d}",
            q,
            "oos",
            ages[i % 3],
            "tamil",
            [],
            expect_oos=True,
            category="oos",
        )

    assert len(records) == 440, f"Expected 440 cases, got {len(records)}"

    # Strict stratified 50/50 dev vs holdout split within each category
    by_cat: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    for pair in records:
        by_cat.setdefault(pair[1]["category"], []).append(pair)

    dev_cases: List[Dict[str, Any]] = []
    holdout_cases: List[Dict[str, Any]] = []
    all_cases: List[Dict[str, Any]] = []
    all_meta: List[Dict[str, Any]] = []

    for cat, items in by_cat.items():
        for idx, (case, meta) in enumerate(items):
            split = "dev" if idx % 2 == 0 else "holdout"
            meta["split"] = split
            all_cases.append(case)
            all_meta.append(meta)
            if split == "dev":
                dev_cases.append(case)
            else:
                holdout_cases.append(case)

    dev_norm = {normalize_query(c["query"]) for c in dev_cases}
    hold_norm = {normalize_query(c["query"]) for c in holdout_cases}
    overlap = dev_norm & hold_norm
    assert not overlap, f"Leakage detected between dev and holdout: {overlap}"
    assert len(dev_cases) == 220 and len(holdout_cases) == 220

    return all_cases, all_meta


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    all_cases, all_meta = build_cases()
    meta_by_id = {m["id"]: m for m in all_meta}
    dev_cases = [c for c in all_cases if meta_by_id[c["id"]]["split"] == "dev"]
    hold_cases = [c for c in all_cases if meta_by_id[c["id"]]["split"] == "holdout"]

    write_jsonl(OUT_DIR / "golden_eval_v2.jsonl", all_cases)
    write_jsonl(OUT_DIR / "golden_eval_v2_dev.jsonl", dev_cases)
    write_jsonl(OUT_DIR / "golden_eval_v2_holdout.jsonl", hold_cases)
    write_jsonl(OUT_DIR / "golden_eval_v2_meta.jsonl", all_meta)

    cats = Counter(m["category"] for m in all_meta)
    print(f"Wrote {len(all_cases)} total cases ({len(dev_cases)} dev / {len(hold_cases)} holdout)")
    print(f"Category counts: {dict(cats)}")


if __name__ == "__main__":
    main()
