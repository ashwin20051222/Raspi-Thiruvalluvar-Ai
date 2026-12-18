"""Unit & integration tests for the isolated Phase 5 training pipeline."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.build_dataset import build_unified_dataset, build_v3_datasets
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
from training.verify_gguf import audit_dataset_splits


def test_system_prompt_matches_rust_llm_rs_exactly() -> None:
    """Ensure Python prompt builder stays byte-identical to crates/kural-ai/src/llm.rs."""
    rust_src = (REPO_ROOT / "crates" / "kural-ai" / "src" / "llm.rs").read_text(encoding="utf-8")

    # Verify the core literal strings inside Rust source match Python outputs
    expected_snippets = [
        "சிறுவருக்கு எளிய, இனிய கொடுந்தமிழ் கதை நடையில்",
        "மாணவர் மற்றும் இளைஞருக்கு நடைமுறை வாழ்க்கை உதாரணத்துடன் எளிய கொடுந்தமிழில்",
        "பெரியோருக்கும் அறிஞருக்கும் ஆழமான, தெளிவான கொடுந்தமிழ் விளக்கத்துடன்",
        "2 முதல் 4 தெளிவான தமிழ் வாக்கியங்களில் பதில் கூறுங்கள். புள்ளிகள், நட்சத்திரங்கள், ஈமோஜி தவிர்த்து இயல்பான பேச்சு நடையில் எழுதுங்கள்.",
        "a child using simple, warm storytelling",
        "a student or young adult with practical clarity",
        "an adult reader with philosophical depth",
        "Answer in 2 to 4 concise, natural English sentences tailored for",
        "Use plain spoken prose without markdown, lists, or emojis.",
    ]
    for snippet in expected_snippets:
        assert snippet in rust_src, f"Rust prompt literal drifted: {snippet!r}"

    # Verify exact prompt formatting across all combinations
    ta_kids = build_system_prompt(LANG_TAMIL, AGE_KIDS, None)
    assert ta_kids == (
        "நீங்கள் திருவள்ளுவர் AI. சிறுவருக்கு எளிய, இனிய கொடுந்தமிழ் கதை நடையில் 2 முதல் 4 தெளிவான தமிழ் "
        "வாக்கியங்களில் பதில் கூறுங்கள். புள்ளிகள், நட்சத்திரங்கள், ஈமோஜி தவிர்த்து "
        "இயல்பான பேச்சு நடையில் எழுதுங்கள்."
    )
    ta_adult_391 = build_system_prompt(LANG_TAMIL, AGE_ADULT, 391)
    assert ta_adult_391 == (
        "நீங்கள் திருவள்ளுவர் AI. குறள் 391 குறித்து பெரியோருக்கும் அறிஞருக்கும் ஆழமான, தெளிவான கொடுந்தமிழ் "
        "விளக்கத்துடன் 2 முதல் 4 தெளிவான தமிழ் வாக்கியங்களில் பதில் கூறுங்கள். புள்ளிகள், நட்சத்திரங்கள், "
        "ஈமோஜி தவிர்த்து இயல்பான பேச்சு நடையில் எழுதுங்கள்."
    )
    en_youth = build_system_prompt(LANG_ENGLISH, AGE_YOUTH, None)
    assert en_youth == (
        "You are Thiruvalluvar AI. Answer in 2 to 4 concise, natural English sentences tailored for "
        "a student or young adult with practical clarity. Use plain spoken prose without markdown, "
        "lists, or emojis."
    )
    en_kids_1 = build_system_prompt(LANG_ENGLISH, AGE_KIDS, 1)
    assert en_kids_1 == (
        "You are Thiruvalluvar AI. Focus on Kural 1 when relevant. Answer in 2 to 4 concise, "
        "natural English sentences tailored for a child using simple, warm storytelling. "
        "Use plain spoken prose without markdown, lists, or emojis."
    )


def test_age_group_and_language_mapping() -> None:
    assert normalize_age_group("Kids") == AGE_KIDS
    assert normalize_age_group("Teenagers") == AGE_YOUTH
    assert normalize_age_group("Teens") == AGE_YOUTH
    assert normalize_age_group("Youth") == AGE_YOUTH
    assert normalize_age_group("Adults") == AGE_ADULT
    assert normalize_age_group("Adult") == AGE_ADULT

    assert normalize_age_group("குழந்தைகள்") == AGE_KIDS
    assert normalize_age_group("பதின்ம வயதினர்") == AGE_YOUTH
    assert normalize_age_group("இளைஞர்கள்") == AGE_YOUTH
    assert normalize_age_group("பெரியவர்கள்") == AGE_ADULT
    assert normalize_age_group("மூத்தோர்") == AGE_ADULT
    assert normalize_age_group("Everyone") is None
    assert normalize_age_group("அனைவரும்") is None
    assert is_unspecified_age_label("Everyone") is True
    assert is_unspecified_age_label("அனைவரும்") is True
    assert is_unspecified_age_label("Kids") is False
    assert normalize_age_group("") is None

    assert infer_age_group("Education", "student_study", "How to focus?") == AGE_YOUTH
    assert infer_age_group("Governance", "political_ethics", "What is good statecraft?") == AGE_ADULT

    assert normalize_language("ta", "hello") == LANG_TAMIL
    assert normalize_language("English", "வணக்கம்") == LANG_ENGLISH
    assert normalize_language(None, "அகர முதல எழுத்தெல்லாம்") == LANG_TAMIL
    assert normalize_language(None, "Wisdom begins with kindness") == LANG_ENGLISH


def test_spoken_tts_cleaning_and_couplet_breaks() -> None:
    raw_md = "## Heading\n- **Kindness** heals 😊 and builds `trust`! (query 32) (Kids tip 1)"
    cleaned = clean_spoken_text(raw_md, lang=LANG_ENGLISH, preserve_couplets=False)
    assert "**" not in cleaned
    assert "##" not in cleaned
    assert "😊" not in cleaned
    assert "`" not in cleaned
    assert "(query 32)" not in cleaned
    assert "(Kids tip 1)" not in cleaned
    assert "Kindness heals and builds trust!" in cleaned

    # Preserve Tamil Adi 1 / Adi 2 break when joined with " / "
    raw_ta = '391-வது குறள்: "கற்க கசடறக் கற்பவை கற்றபின் / நிற்க அதற்குத் தக." — பொருள் இதுவே. <think>secret</think> (பதின்ம வயதினர் - நடைமுறைக் குறிப்பு 2)'
    cleaned_ta = clean_spoken_text(raw_ta, lang=LANG_TAMIL, preserve_couplets=True)
    assert "கற்க கசடறக் கற்பவை கற்றபின்\nநிற்க அதற்குத் தக." in cleaned_ta
    assert "<think>" not in cleaned_ta
    assert "secret" not in cleaned_ta
    assert "நடைமுறைக் குறிப்பு" not in cleaned_ta

    # Practical note deduplication vs. weaving
    ans_with_dup = "Thirukkural teaches kindness. Action step: Say one kind sentence today."
    assert weave_practical_note(ans_with_dup, "Say one kind sentence today.", LANG_ENGLISH) == ans_with_dup

    ans_new = "Thirukkural values steady learning."
    woven = weave_practical_note(ans_new, "Revise one page every evening", LANG_ENGLISH)
    assert woven == "Thirukkural values steady learning. Revise one page every evening."

    assert ensure_terminal_punctuation("வல்லறிதல் வேந்தன் தொழில்..") == "வல்லறிதல் வேந்தன் தொழில்."
    assert ensure_terminal_punctuation("(பிராக்டிஸ் பண்ணு.).") == "(பிராக்டிஸ் பண்ணு.)"


def test_build_unified_dataset_isolation_and_zero_leakage(tmp_path: Path) -> None:
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()

    # 1. Synthetic age-tiered EN file
    en_tiered = [
        {
            "id": 1,
            "age_group": "Kids",
            "question": "Why should kids share toys?",
            "answer": "**Sharing** makes playtime happier! Action step: Share a pencil today.",
            "practical_takeaway": "Share a pencil today.",
            "language": "en",
            "verification_status": "verified",
        },
        {
            "id": 2,
            "age_group": "Teenagers",
            "question": "How do teens handle peer pressure?",
            "answer": "Choose loyal friends who respect your goals.",
            "practical_takeaway": "Say no firmly when needed.",
            "language": "en",
            "verification_status": "verified",
        },
        {
            "id": 3,
            "age_group": "Adults",
            "question": "What is Kural 1500?",
            "answer": "Thirukkural has 1,330 couplets, so Kural 1500 does not exist.",
            "practical_takeaway": "",
            "language": "en",
            "verification_status": "out_of_scope",
        },
    ]
    (ds_dir / "kids_teens_adults_en.json").write_text(json.dumps(en_tiered), encoding="utf-8")

    # 2. Synthetic age-tiered TA file + needs_verification skip row
    ta_tiered = [
        {
            "id": 1,
            "age_group": "குழந்தைகள்",
            "question": "சிறுவர்கள் ஏன் உண்மை பேச வேண்டும்?",
            "answer": "உண்மை பேசுவது மனதைத் தைரியமாக்கும். (குழந்தைகள் - நடைமுறைக் குறிப்பு 1)",
            "language": "ta",
            "verification_status": "verified",
        },
        {
            "id": 2,
            "age_group": "பதின்ம வயதினர்",
            "question": "மாணவர்களுக்குக் கல்வி ஏன் முக்கியம்?",
            "answer": '"கற்க கசடறக் கற்பவை கற்றபின் / நிற்க அதற்குத் தக." கல்வி வாழ்க்கையை உயர்த்தும்.',
            "language": "ta",
            "verification_status": "verified",
        },
        {
            "id": 3,
            "age_group": "பெரியவர்கள்",
            "question": "அலுவலகத்தில் பொறுமை ஏன் அவசியம்?",
            "answer": "பொறுமை சினத்தைத் தணித்துச் சிறந்த முடிவெடுக்க உதவும்.",
            "language": "ta",
            "verification_status": "verified",
        },
        {
            "id": 4,
            "age_group": "பெரியவர்கள்",
            "question": "Skip me question?",
            "answer": "Unverified placeholder",
            "language": "ta",
            "verification_status": "needs_verification",
        },
    ]
    (ds_dir / "kids_teens_adults_ta.json").write_text(json.dumps(ta_tiered, ensure_ascii=False), encoding="utf-8")

    # 3. Extra JSONL file passed via --extra-qa-json
    extra_jsonl = tmp_path / "extra_future_50k.jsonl"
    extra_rows = [
        {
            "question": f"Future study question {i}?",
            "answer": f"Future study answer {i} rooted in Thirukkural learning.",
            "category": "Education",
            "intent": "student_study",
            "language": "en",
            "verification_status": "verified",
        }
        for i in range(25)
    ]
    extra_jsonl.write_text("\n".join(json.dumps(r) for r in extra_rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    summary = build_unified_dataset(
        datasets_dir=ds_dir,
        extra_qa_json=[extra_jsonl],
        db_path=REPO_ROOT / "data" / "thirukkural.db",
        kb_path=REPO_ROOT / "seed_data" / "knowledge_base.json",
        out_dir=out_dir,
        max_per_json=None,
        db_upsample=2,
        kb_upsample=3,
        val_ratio=0.05,
        seed=123,
        include_boundary=True,
    )

    assert summary["ingestion_counters"]["skipped:kids_teens_adults_ta.json:needs_verification"] == 1
    assert summary["ingestion_counters"]["accepted:sqlite_db"] == 1330 * 6
    assert summary["val_rows_final"] > 0

    audit = audit_dataset_splits(out_dir / "train.jsonl", out_dir / "val.jsonl")
    assert audit["cross_split_overlap"] == 0
    assert audit["tamil_couplet_newline_rows"] > 1000

    # Verify Tamil Adult sqlite rows have no trailing '...' truncation
    for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["meta"]["source"] == "sqlite_db" and rec["meta"]["language"] == "ta" and rec["meta"]["age_group"] == "Adult":
            assert not rec["messages"][2]["content"].rstrip().endswith("...")


def test_colab_notebook_valid_ast_and_locked_flags() -> None:
    nb_path = REPO_ROOT / "training" / "colab_finetune_qwen35_2b.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_sources = []
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code":
            ast.parse(src)
            code_sources.append(src)
    full_code = "\n".join(code_sources)
    for required in (
        "unsloth/Qwen3.5-2B",
        "enable_thinking=False",
        "q4_k_m",
        "load_in_4bit",
        "drive.mount",
        "resume_from_checkpoint",
        "HF_PUSH_ENABLED = False",
        'RUN_VERSION = "v3"',
        "TRAIN_MODE",
        "fresh_from_base",
        "continue_from_v2_lora",
        "dataset_bundle*.zip",
        "strip_think_tags",
        'getattr(tokenizer, "tokenizer", tokenizer)',
        "gguf_staging_gguf",
        "mmproj",
        "SHA256SUMS",
    ):
        assert required in full_code, f"Missing required token in Colab notebook: {required}"


def test_v2_nested_and_multiturn_ingestion_filters_rejected_and_tanglish(tmp_path: Path) -> None:
    import zipfile

    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()

    # General audience ("Everyone" / "அனைவரும்") + "மூத்தோர்"
    (ds_dir / "new_like.json").write_text(
        json.dumps(
            [
                {
                    "age_group": "Everyone",
                    "category": "Education",
                    "intent": "student_study",
                    "question": "How does Kural 391 help students?",
                    "answer": "Learn without flaws and live by what you learned.",
                    "language": "en",
                    "verification_status": "verified",
                },
                {
                    "age_group": "மூத்தோர்",
                    "question": "முதுமையில் அமைதி தரும் குறள் கருத்து என்ன?",
                    "answer": "இன்சொல் பேசுவது மன அமைதியைத் தரும்.",
                    "language": "ta",
                    "verification_status": "verified",
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Approved vs rejected inside thiruvalluvar_conversational_qa_v1/
    conv_dir = ds_dir / "thiruvalluvar_conversational_qa_v1"
    conv_dir.mkdir()
    (conv_dir / "standalone_qa.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "record_id": "TAQA-1",
                        "primary_intent": "kural_meaning",
                        "question": {"text": "குறள் 1 பொருள் என்ன?", "language": "ta"},
                        "answer": {"text": "எழுத்துகளுக்கு அகரம் போல உலகிற்கு இறைவன் முதல்.", "language": "ta"},
                        "quality": {"status": "accepted"},
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "record_id": "TAQA-2",
                        "primary_intent": "kural_meaning",
                        "question": {"text": "Bad rejected question?", "language": "en"},
                        "answer": {"text": "Rejected answer.", "language": "en"},
                        "quality": {"status": "rejected"},
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "record_id": "TAQA-3",
                        "primary_intent": "kural_meaning",
                        "question": {"text": "Kural 2 meaning enna?", "language": "ta_latn"},
                        "answer": {"text": "Thooya arivu vadivaaga...", "language": "ta_latn"},
                        "quality": {"status": "accepted"},
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (conv_dir / "conversations.jsonl").write_text(
        json.dumps(
            {
                "conversation_id": "TACV-1",
                "scenario_type": "pronoun_resolution",
                "turns": [
                    {
                        "turn_index": 1,
                        "speaker": "user",
                        "message": "வாய்மை என்றால் என்ன?",
                        "language": "ta",
                        "expected_response": {"text": "தீமை இல்லாத சொற்களைப் பேசுவதே வாய்மையாகும்.", "language": "ta"},
                    },
                    {
                        "turn_index": 2,
                        "speaker": "user",
                        "message": "இதற்குக் குறள் சொல்லுங்கள்?",
                        "language": "ta",
                        "expected_response": {"text": "வாய்மை எனப்படுவ தியாதெனின்.", "language": "ta"},
                    },
                ],
                "quality": {"status": "accepted"},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # Zip source with multi-turn + duplicate of TAQA-1
    with zipfile.ZipFile(ds_dir / "thiruvalluvar_ai.zip", "w") as zf:
        zf.writestr(
            "thiruvalluvar_ai/01_supervised_finetuning/combined/train.jsonl",
            "\n".join(
                [
                    json.dumps(
                        {
                            "record_id": "TVAI-1",
                            "language": "ta",
                            "category": "kural_meaning",
                            "messages": [
                                {"role": "user", "content": "குறள் 1 பொருள் என்ன?"},
                                {"role": "assistant", "content": "எழுத்துகளுக்கு அகரம் போல உலகிற்கு இறைவன் முதல்."},
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        {
                            "record_id": "TVAI-2",
                            "language": "en",
                            "category": "theme_reasoning",
                            "messages": [
                                {"role": "user", "content": "Why does Thirukkural value gratitude?"},
                                {"role": "assistant", "content": "Gratitude preserves moral bonds across life."},
                                {"role": "user", "content": "Give one more example?"},
                                {"role": "assistant", "content": "Remembering help in adversity."},
                            ],
                        },
                        ensure_ascii=False,
                    ),
                ]
            )
            + "\n",
        )

    out_dir = tmp_path / "out_v2"
    summary = build_unified_dataset(
        datasets_dir=ds_dir,
        extra_qa_json=[],
        db_path=None,
        kb_path=None,
        out_dir=out_dir,
        val_ratio=0.0,
        seed=7,
        include_boundary=False,
        include_v2_sources=True,
    )
    assert summary["ingestion_counters"]["skipped:thiruvalluvar_conversational_qa_v1/standalone_qa.jsonl:quality_rejected"] == 1
    assert summary["ingestion_counters"]["skipped:thiruvalluvar_conversational_qa_v1/standalone_qa.jsonl:tanglish_output"] == 1
    assert summary["duplicates_removed"] == 1
    assert summary["unique_records"] == 5


def test_rtx2050_dry_run_smoke_script(tmp_path: Path) -> None:
    train_p = tmp_path / "train.jsonl"
    val_p = tmp_path / "val.jsonl"
    sample = {
        "messages": [
            {"role": "system", "content": build_system_prompt(LANG_ENGLISH, AGE_YOUTH)},
            {"role": "user", "content": "What is Kural 1?"},
            {"role": "assistant", "content": "Kural 1 teaches reverence for wisdom."},
        ]
    }
    train_p.write_text(json.dumps(sample) + "\n", encoding="utf-8")
    val_p.write_text(json.dumps(sample) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "training" / "train_local_rtx2050.py"),
            "--train-jsonl",
            str(train_p),
            "--val-jsonl",
            str(val_p),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert "Dry-run validation PASSED" in proc.stdout


def test_packaging_excludes_training_artifacts() -> None:
    pkgbuild = (REPO_ROOT / "packaging" / "arch" / "PKGBUILD").read_text(encoding="utf-8")
    build_deb = (REPO_ROOT / "packaging" / "linux" / "build_deb.sh").read_text(encoding="utf-8")
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")

    for script_name, text in (("PKGBUILD", pkgbuild), ("build_deb.sh", build_deb)):
        assert not re.search(r"(?:install|cp)\b.*\btraining(?:_datasets)?/", text), (
            f"{script_name} must never copy training/ into shipping package"
        )
        assert "Phase 5 isolation guard" in text, f"Missing isolation guard in {script_name}"

    for ignore_pat in ("/training_datasets/", "/training/output/", "/training/work/", "training/**/*.gguf"):
        assert ignore_pat in gitignore


def test_colab_notebook_train_mode_branches_in_ast() -> None:
    nb_path = REPO_ROOT / "training" / "colab_finetune_qwen35_2b.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    full_code = "\n".join(code_sources)
    tree = ast.parse(full_code)

    run_version_vals = [
        node.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "RUN_VERSION" for t in node.targets)
        and isinstance(node.value, ast.Constant)
    ]
    assert run_version_vals == ["v3"]

    string_literals = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert "fresh_from_base" in string_literals
    assert "continue_from_v2_lora" in string_literals
    assert "dataset_bundle_v3.zip" in full_code
    assert "dataset_bundle_v3_delta.zip" in full_code


def test_v3_tamil_f1_streaming_ingestion_and_zero_leakage(tmp_path: Path) -> None:
    v2_dir = tmp_path / "v2_base"
    v2_dir.mkdir()
    v2_train = [
        {
            "messages": [
                {"role": "system", "content": build_system_prompt(LANG_ENGLISH, AGE_YOUTH, 1)},
                {"role": "user", "content": "What does Kural 1 teach?"},
                {"role": "assistant", "content": "Kural 1 teaches that God is the origin of the world."},
            ],
            "meta": {"source": "sqlite_db", "language": "en", "age_group": "Youth", "seed_kural": 1, "status": "verified"},
        },
        {
            "messages": [
                {"role": "system", "content": build_system_prompt(LANG_TAMIL, AGE_ADULT, 2)},
                {"role": "user", "content": "குறள் 2 பொருள் என்ன?"},
                {"role": "assistant", "content": "தூய அறிவு வடிவான இறைவனைத் தொழாதவர் கற்ற கல்வியால் பயனில்லை."},
            ],
            "meta": {"source": "sqlite_db", "language": "ta", "age_group": "Adult", "seed_kural": 2, "status": "verified"},
        },
    ]
    (v2_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in v2_train) + "\n",
        encoding="utf-8",
    )
    (v2_dir / "val.jsonl").write_text("", encoding="utf-8")

    f1_rows = [
        {
            "id": f"F1-{i}",
            "category": "fill_blank" if i == 0 else "kural_meaning",
            "topic": "கல்வி" if i % 2 == 0 else "ஒழுக்கம்",
            "question": (
                "கற்க கசடறக் கற்பவை கற்றபின் ______ அதற்குத் தக."
                if i == 0
                else f"குறள் {390 + i} உணர்த்தும் கருத்து என்ன?"
            ),
            "answer": (
                "<think>internal reasoning</think> விடுபட்ட சொல்: ______ (நிற்க). கற்றபடி நடக்க வேண்டும்."
                if i == 0
                else f"<think>hidden {i}</think> குறள் {390 + i} நற்பண்பையும் கல்வியையும் வலியுறுத்துகிறது."
            ),
            "kural_numbers": [391] if i == 0 else [390 + i],
            "explanation": "கல்வி விளக்கம்",
            "example": "மாணவர் பயிற்சி",
        }
        for i in range(8)
    ]

    f1_path = tmp_path / "tamil_f_1.json"
    lines = ["["]
    for row in f1_rows:
        lines.append(json.dumps(row, ensure_ascii=False) + ",")
    # Simulated truncated/corrupted binary tail after valid JSON lines
    valid_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    corrupt_tail = b'{"id": "F1-CORRUPT", "question": "broken \x00\xff\xfe\xfd'
    f1_path.write_bytes(valid_bytes + corrupt_tail)

    out_dir = tmp_path / "out_v3"
    summary = build_v3_datasets(
        tamil_f1_path=f1_path,
        v2_base_dir=v2_dir,
        datasets_dir=None,
        db_path=None,
        kb_path=None,
        out_dir=out_dir,
        val_ratio=0.25,
        seed=42,
    )

    assert summary["raw_rows"] == 8
    assert summary["accepted"] == 8
    assert summary["brand_new_unique_rows"] == 8

    all_records = []
    for split_file in (out_dir / "train.jsonl", out_dir / "val.jsonl"):
        for line in split_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                all_records.append(json.loads(line))

    f1_ingested = [r for r in all_records if r["meta"]["source"] == "tamil_f_1.json"]
    assert len(f1_ingested) == 8
    assert any(r["meta"]["seed_kural"] == 391 for r in f1_ingested)

    blank_rows = [r for r in f1_ingested if "______" in r["messages"][1]["content"]]
    assert len(blank_rows) == 1
    assert "______" in blank_rows[0]["messages"][2]["content"]
    assert "<think>" not in blank_rows[0]["messages"][2]["content"]
    assert "internal reasoning" not in blank_rows[0]["messages"][2]["content"]

    for r in f1_ingested:
        assert "<think>" not in r["messages"][2]["content"]

    full_audit = audit_dataset_splits(out_dir / "train.jsonl", out_dir / "val.jsonl")
    assert full_audit["cross_split_overlap"] == 0
    delta_audit = audit_dataset_splits(out_dir / "delta" / "train.jsonl", out_dir / "delta" / "val.jsonl")
    assert delta_audit["cross_split_overlap"] == 0
