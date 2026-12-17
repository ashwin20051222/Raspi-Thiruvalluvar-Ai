#!/usr/bin/env python3
"""Pytest suite verifying LangChain RAG pipeline, golden_eval_v2 splits, and LangSmith sync."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

EVAL_LAB_DIR = Path(__file__).resolve().parent.parent
if str(EVAL_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_LAB_DIR))

from build_golden_v2 import normalize_query  # noqa: E402
from rag_pipeline import ThirukkuralSqliteRetriever, build_langchain_retrieval_chain  # noqa: E402
from run_dual_eval import compute_recall_at_k  # noqa: E402
from sync_langsmith import read_langsmith_env, sync_to_langsmith  # noqa: E402


def test_langchain_sqlite_retriever_exact_and_kids_division_filter() -> None:
    retriever = ThirukkuralSqliteRetriever(
        db_path="data/thirukkural.db",
        kb_path="seed_data/knowledge_base.json",
        k=15,
    )
    docs = retriever.invoke("Explain Kural 50")
    assert any(d.metadata.get("kural_number") == 50 for d in docs)

    chain = build_langchain_retrieval_chain(
        db_path="data/thirukkural.db",
        kb_path="seed_data/knowledge_base.json",
        k=15,
    )
    kids_out = chain.invoke({"query": "Kural 1101", "age": "kids"})
    assert 1101 not in kids_out["cited_kurals"]

    adult_out = chain.invoke({"query": "Kural 1101", "age": "adult"})
    assert 1101 in adult_out["cited_kurals"]


def test_golden_v2_size_and_dev_holdout_leakage_guard() -> None:
    ds_dir = Path("eval_lab/datasets")
    all_rows = [json.loads(l) for l in (ds_dir / "golden_eval_v2.jsonl").read_text().splitlines() if l.strip()]
    dev_rows = [json.loads(l) for l in (ds_dir / "golden_eval_v2_dev.jsonl").read_text().splitlines() if l.strip()]
    hold_rows = [json.loads(l) for l in (ds_dir / "golden_eval_v2_holdout.jsonl").read_text().splitlines() if l.strip()]
    meta_rows = [json.loads(l) for l in (ds_dir / "golden_eval_v2_meta.jsonl").read_text().splitlines() if l.strip()]

    assert 300 <= len(all_rows) <= 500
    assert len(all_rows) == len(dev_rows) + len(hold_rows) == len(meta_rows)

    dev_q = {normalize_query(r["query"]) for r in dev_rows}
    hold_q = {normalize_query(r["query"]) for r in hold_rows}
    assert dev_q.isdisjoint(hold_q), "Found overlapping query between dev and holdout"

    cats = {m["category"] for m in meta_rows}
    assert {
        "digits_exact",
        "number_words",
        "ordinals",
        "semantic_topic",
        "kids_inbam",
        "deictic_active",
        "oos",
    }.issubset(cats)


def test_compute_recall_at_k_uses_ranked_and_cited_kurals() -> None:
    inp = [
        {"id": "q1", "expected_kurals": [50], "expect_oos": False},
        {"id": "q2", "expected_kurals": [391], "expect_oos": False},
        {"id": "q3", "expected_kurals": [], "expect_oos": True},
    ]
    res = [
        {"id": "q1", "cited_kurals": [], "reranked_kurals": [1, 2, 3, 4, 50], "stage1_top15_kurals": []},
        {"id": "q2", "cited_kurals": [], "reranked_kurals": [10, 20, 30, 40, 60, 391], "stage1_top15_kurals": []},
        {"id": "q3", "cited_kurals": [], "reranked_kurals": [], "stage1_top15_kurals": []},
    ]
    assert compute_recall_at_k(inp, res, k=5) == pytest.approx(0.5)
    assert compute_recall_at_k(inp, res, k=15) == pytest.approx(1.0)


def test_sync_langsmith_env_only_keys_and_mock_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Even if a .env file exists on disk, sync_langsmith must never read API keys from files.
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_WORKSPACE_ID", raising=False)

    env_cfg = read_langsmith_env()
    assert env_cfg["api_key"] is None

    traces = tmp_path / "rag_traces.jsonl"
    traces.write_text(
        json.dumps(
            {
                "trace_id": "11111111-1111-4111-8111-111111111111",
                "timestamp_utc": "2026-12-18T00:00:00Z",
                "age_group": "adult",
                "ui_lang": "tamil",
                "route": "local_llm",
                "redacted_query": "Explain Kural 50",
                "stt_text": "Explain Kural 50",
                "parsed_kural_id": 50,
                "db_hit": True,
                "stage_latencies_ms": {
                    "rrf_ms": 4,
                    "rerank_ms": 5,
                    "llm_ttft_ms": 180,
                    "llm_total_ms": 700,
                    "first_audio_ms": 110,
                    "total_ms": 720,
                },
                "cited_kurals": [50],
                "guardrail_stage": "output",
                "guardrail_decision": "allow",
                "sentence_governor_stats": {"chunks_emitted": 2},
                "tts_rtf": 0.41,
                "error_reason": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary = tmp_path / "eval_summary.json"
    summary.write_text(
        json.dumps(
            {
                "dataset": "golden_eval_v2.jsonl",
                "layer_a": {
                    "v2_all": {
                        "embeddings_loaded": True,
                        "total_cases": 440,
                        "recall_at_1": 0.85,
                        "recall_at_3": 0.90,
                        "recall_at_15": 0.95,
                        "mrr_at_10": 0.88,
                        "citation_grounding_rate": 1.0,
                        "oos_f1": 0.85,
                        "age_tier_accuracy": 1.0,
                        "exact_p50_ms": 0.1,
                        "semantic_p95_ms": 22.5,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # Without --mock and without LANGSMITH_API_KEY, must fail loudly
    with pytest.raises(RuntimeError):
        sync_to_langsmith(traces_path=traces, summary_path=summary, mock=False)

    # With --mock, prepares and uploads 1 trace span + 1 parity summary
    monkeypatch.setenv("LANGSMITH_WORKSPACE_ID", "ws_test_123")
    report = sync_to_langsmith(traces_path=traces, summary_path=summary, mock=True)
    assert report["mode"] == "mock"
    assert report["workspace_scoped"] is True
    assert report["runs_uploaded"] == 2
    assert len(report["mock_runs"]) == 2
    assert report["mock_runs"][0]["outputs"]["db_hit"] is True
    assert report["mock_runs"][0]["outputs"]["guardrail_decision"] == "allow"
    assert report["mock_runs"][0]["outputs"]["tts_rtf"] == pytest.approx(0.41)
    assert report["mock_runs"][1]["name"] == "thiruvalluvar_rust_eval_parity"
