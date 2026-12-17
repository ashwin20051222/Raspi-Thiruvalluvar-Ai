#!/usr/bin/env python3
"""Offline-to-LangSmith trace and eval-parity sync tool (host dev lab only).

Reads `LANGSMITH_API_KEY` and optional `LANGSMITH_WORKSPACE_ID` strictly from
process environment variables (`os.environ`), NEVER from credential files or `.env`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_ENDPOINT = "https://api.smith.langchain.com"
DEFAULT_PROJECT = "raspi-thiruvalluvar-v1.2"


def read_langsmith_env() -> Dict[str, Optional[str]]:
    """Read LangSmith configuration strictly from process environment variables."""
    api_key = os.environ.get("LANGSMITH_API_KEY", "").strip() or None
    workspace_id = os.environ.get("LANGSMITH_WORKSPACE_ID", "").strip() or None
    endpoint = (
        os.environ.get("LANGSMITH_ENDPOINT", DEFAULT_ENDPOINT).strip()
        or DEFAULT_ENDPOINT
    )
    project = (
        os.environ.get("LANGSMITH_PROJECT", DEFAULT_PROJECT).strip()
        or DEFAULT_PROJECT
    )
    return {
        "api_key": api_key,
        "workspace_id": workspace_id,
        "endpoint": endpoint,
        "project": project,
    }


def _coerce_uuid(candidate: Optional[str]) -> str:
    if candidate:
        try:
            return str(uuid.UUID(candidate))
        except ValueError:
            pass
    return str(uuid.uuid5(uuid.NAMESPACE_URL, candidate or str(uuid.uuid4())))


def trace_span_to_run_payload(
    span: Dict[str, Any], project: str
) -> Dict[str, Any]:
    """Convert one `RagTraceSpan` JSON record into a LangSmith run payload."""
    ts = span.get("timestamp_utc") or datetime.now(timezone.utc).isoformat()
    route = span.get("route", "unknown")
    lat = span.get("stage_latencies_ms") or {}
    return {
        "id": _coerce_uuid(span.get("trace_id")),
        "name": f"thiruvalluvar_rag_{route}",
        "run_type": "chain",
        "project_name": project,
        "start_time": ts,
        "end_time": ts,
        "inputs": {
            "redacted_query": span.get("redacted_query", ""),
            "stt_text": span.get("stt_text"),
            "age_group": span.get("age_group"),
            "ui_lang": span.get("ui_lang"),
            "parsed_kural_id": span.get("parsed_kural_id"),
            "route": route,
        },
        "outputs": {
            "cited_kurals": span.get("cited_kurals", []),
            "db_hit": bool(span.get("db_hit", False)),
            "out_of_scope": bool(span.get("out_of_scope", False)),
            "guardrail_stage": span.get("guardrail_stage"),
            "guardrail_decision": span.get("guardrail_decision"),
            "guardrail_flags": span.get("guardrail_flags", []),
            "governance_adjustments": span.get("governance_adjustments", []),
            "sentence_governor_stats": span.get("sentence_governor_stats"),
            "tts_rtf": span.get("tts_rtf"),
            "error_reason": span.get("error_reason"),
        },
        "extra": {
            "metadata": {
                "stage_latencies_ms": lat,
                "max_vec_cosine": span.get("max_vec_cosine", 0.0),
                "max_rrf_score": span.get("max_rrf_score", 0.0),
                "rerank_top_score": span.get("rerank_top_score"),
                "degraded_mode": bool(span.get("degraded_mode", False)),
            }
        },
        "error": span.get("error_reason"),
    }


def summary_to_langsmith_run_payload(
    layer_a: Dict[str, Any], dataset_name: str, project: str
) -> Dict[str, Any]:
    """Build a LangSmith run matching `crates/kural-lab/src/langsmith.rs` schema."""
    now_iso = datetime.now(timezone.utc).isoformat()
    metrics = {
        "dataset": dataset_name,
        "embeddings_loaded": bool(layer_a.get("embeddings_loaded", False)),
        "total_cases": int(layer_a.get("total_cases", 0)),
        "recall_at_1": float(layer_a.get("recall_at_1", 0.0)),
        "recall_at_3": float(layer_a.get("recall_at_3", 0.0)),
        "recall_at_15": float(layer_a.get("recall_at_15", 0.0)),
        "mrr_at_10": float(layer_a.get("mrr_at_10", 0.0)),
        "citation_grounding_rate": float(layer_a.get("citation_grounding_rate", 0.0)),
        "oos_f1": float(layer_a.get("oos_f1", 0.0)),
        "age_tier_accuracy": float(layer_a.get("age_tier_accuracy", 0.0)),
        "exact_p50_ms": float(layer_a.get("exact_p50_ms", 0.0)),
        "semantic_p95_ms": float(layer_a.get("semantic_p95_ms", 0.0)),
    }
    return {
        "id": str(uuid.uuid4()),
        "name": "thiruvalluvar_rust_eval_parity",
        "run_type": "chain",
        "session_name": project,
        "project_name": project,
        "start_time": now_iso,
        "end_time": now_iso,
        "inputs": metrics,
        "outputs": metrics,
    }


@dataclass
class MockLangSmithClient:
    """In-memory LangSmith SDK stand-in used when verifying offline without an API key."""

    recorded_runs: List[Dict[str, Any]]

    def create_run(self, **kwargs: Any) -> None:
        self.recorded_runs.append(kwargs)


def load_trace_spans(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    spans: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                spans.append(json.loads(s))
    return spans


def upload_runs(
    runs: List[Dict[str, Any]],
    *,
    client: Any,
) -> int:
    uploaded = 0
    for run in runs:
        payload = {
            "id": run["id"],
            "name": run["name"],
            "run_type": run["run_type"],
            "project_name": run.get("project_name") or run.get("session_name"),
            "start_time": run.get("start_time"),
            "end_time": run.get("end_time"),
            "inputs": run.get("inputs", {}),
            "outputs": run.get("outputs", {}),
            "extra": run.get("extra"),
            "error": run.get("error"),
        }
        # Strip None optional keys cleanly for Client.create_run
        clean_payload = {k: v for k, v in payload.items() if v is not None}
        client.create_run(**clean_payload)
        uploaded += 1
    return uploaded


def sync_to_langsmith(
    *,
    traces_path: Optional[Path] = None,
    summary_path: Optional[Path] = None,
    mock: bool = False,
    client_override: Any = None,
) -> Dict[str, Any]:
    env_cfg = read_langsmith_env()
    project = env_cfg["project"] or DEFAULT_PROJECT
    endpoint = env_cfg["endpoint"] or DEFAULT_ENDPOINT

    runs: List[Dict[str, Any]] = []
    if traces_path is not None:
        for span in load_trace_spans(traces_path):
            runs.append(trace_span_to_run_payload(span, project=project))
    if summary_path is not None and summary_path.is_file():
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        layer_a = summary_data.get("layer_a", {}).get("v2_all") or summary_data
        dataset_name = summary_data.get("dataset", "golden_eval_v2.jsonl")
        runs.append(summary_to_langsmith_run_payload(layer_a, dataset_name, project=project))

    if client_override is not None:
        client = client_override
        mode = "custom"
    elif mock:
        client = MockLangSmithClient(recorded_runs=[])
        mode = "mock"
    else:
        api_key = env_cfg["api_key"]
        if not api_key:
            raise RuntimeError(
                "LANGSMITH_API_KEY env var is unset; export LANGSMITH_API_KEY before live sync "
                "or pass --mock for dry-run verification (never read keys from disk)."
            )
        from langsmith import Client  # imported strictly for live upload

        headers: Dict[str, str] = {}
        if env_cfg["workspace_id"]:
            headers["X-Tenant-Id"] = env_cfg["workspace_id"]
        client = Client(
            api_url=endpoint,
            api_key=api_key,
            info=None,
            hide_inputs=False,
            hide_outputs=False,
        )
        if headers and hasattr(client, "session"):
            client.session.headers.update(headers)
        mode = "live"

    count = upload_runs(runs, client=client)
    return {
        "mode": mode,
        "endpoint": endpoint,
        "project": project,
        "workspace_scoped": bool(env_cfg["workspace_id"]),
        "runs_prepared": len(runs),
        "runs_uploaded": count,
        "mock_runs": getattr(client, "recorded_runs", None),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sync offline rag_traces.jsonl & eval summaries to LangSmith"
    )
    parser.add_argument("--traces", type=Path, help="Path to rag_traces.jsonl")
    parser.add_argument("--summary", type=Path, help="Path to eval_summary_*.json")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Verify against an in-memory mock LangSmith client when LANGSMITH_API_KEY is unset",
    )
    args = parser.parse_args()

    try:
        report = sync_to_langsmith(
            traces_path=args.traces,
            summary_path=args.summary,
            mock=args.mock,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    printable = {k: v for k, v in report.items() if k != "mock_runs"}
    print(json.dumps(printable, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
