#!/usr/bin/env python3
"""LangChain evaluation & retrieval pipeline for Raspi Thiruvalluvar (host dev lab only)."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from pydantic import Field

KURAL_NUM_RE = re.compile(
    r"(?:^|\b)(?:thirukkural|kural|குறள்|திருக்குறள்|#)?\s*(\d{1,4})(?:\b|$)",
    re.IGNORECASE,
)


class ThirukkuralSqliteRetriever(BaseRetriever):
    """Read-only LangChain retriever over `data/thirukkural.db` and `seed_data/knowledge_base.json`."""

    db_path: str = Field(default="data/thirukkural.db")
    kb_path: str = Field(default="seed_data/knowledge_base.json")
    k: int = Field(default=15)

    def _connect_readonly(self) -> sqlite3.Connection:
        resolved = Path(self.db_path).resolve()
        return sqlite3.connect(f"file:{resolved}?mode=ro", uri=True)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        del run_manager
        q = (query or "").strip()
        if not q:
            return []

        docs: List[Document] = []
        seen_kurals = set()

        with self._connect_readonly() as conn:
            conn.row_factory = sqlite3.Row

            # 1. Exact Kural number lookup first
            for match in KURAL_NUM_RE.finditer(q):
                num = int(match.group(1))
                if 1 <= num <= 1330 and num not in seen_kurals:
                    row = conn.execute(
                        """
                        SELECT k.number, k.division_id, k.adhikaram_id,
                               a.name_ta AS adhikaram_ta, a.name_en AS adhikaram_en,
                               k.line1_ta, k.line2_ta, k.meaning_mu_va,
                               k.translation_en, k.explanation_en
                        FROM kurals k
                        JOIN adhikarams a ON a.id = k.adhikaram_id
                        WHERE k.number = ?
                        """,
                        (num,),
                    ).fetchone()
                    if row:
                        seen_kurals.add(num)
                        docs.append(self._row_to_doc(row, match_type="exact_number"))

            # 2. FTS5 / LIKE lexical retrieval over Thirukkural corpus
            tokens = [
                t
                for t in re.split(r"[^\w\u0B80-\u0BFF]+", q)
                if len(t) >= 2 and not t.isdigit()
            ]
            if len(docs) < self.k and tokens:
                # Escape FTS5 syntax strictly by quoting individual tokens with double quotes
                fts_terms = [
                    '"' + tok.replace('"', "") + '"'
                    for tok in tokens[:6]
                    if tok.replace('"', "")
                ]
                if fts_terms:
                    fts_query = " OR ".join(fts_terms)
                    try:
                        rows = conn.execute(
                            """
                            SELECT k.number, k.division_id, k.adhikaram_id,
                                   a.name_ta AS adhikaram_ta, a.name_en AS adhikaram_en,
                                   k.line1_ta, k.line2_ta, k.meaning_mu_va,
                                   k.translation_en, k.explanation_en
                            FROM kurals_fts
                            JOIN kurals k ON k.number = kurals_fts.rowid
                            JOIN adhikarams a ON a.id = k.adhikaram_id
                            WHERE kurals_fts MATCH ?
                            ORDER BY bm25(kurals_fts)
                            LIMIT ?
                            """,
                            (fts_query, self.k * 2),
                        ).fetchall()
                        for row in rows:
                            num = int(row["number"])
                            if num not in seen_kurals and len(docs) < self.k:
                                seen_kurals.add(num)
                                docs.append(self._row_to_doc(row, match_type="fts5"))
                    except sqlite3.OperationalError:
                        pass

            if len(docs) < self.k and tokens:
                pat = f"%{tokens[0]}%"
                rows = conn.execute(
                    """
                    SELECT k.number, k.division_id, k.adhikaram_id,
                           a.name_ta AS adhikaram_ta, a.name_en AS adhikaram_en,
                           k.line1_ta, k.line2_ta, k.meaning_mu_va,
                           k.translation_en, k.explanation_en
                    FROM kurals k
                    JOIN adhikarams a ON a.id = k.adhikaram_id
                    WHERE k.line1_ta LIKE ? OR k.line2_ta LIKE ?
                       OR k.meaning_mu_va LIKE ? OR k.translation_en LIKE ?
                       OR k.explanation_en LIKE ? OR a.name_en LIKE ?
                    LIMIT ?
                    """,
                    (pat, pat, pat, pat, pat, pat, self.k),
                ).fetchall()
                for row in rows:
                    num = int(row["number"])
                    if num not in seen_kurals and len(docs) < self.k:
                        seen_kurals.add(num)
                        docs.append(self._row_to_doc(row, match_type="like_fallback"))

        # 3. Knowledge base FAQ records if room remains
        kb_file = Path(self.kb_path)
        if kb_file.is_file() and len(docs) < self.k:
            q_lower = q.lower()
            try:
                entries = json.loads(kb_file.read_text(encoding="utf-8"))
                for entry in entries:
                    kw = f"{entry.get('keywords', '')} {entry.get('question_en', '')} {entry.get('question_ta', '')}".lower()
                    if any(tok.lower() in kw for tok in re.split(r"\s+", q_lower) if len(tok) >= 3):
                        content = (
                            f"[KB #{entry.get('id')}] {entry.get('question_en', '')}\n"
                            f"{entry.get('answer_en', '')}\n{entry.get('answer_ta', '')}"
                        ).strip()
                        docs.append(
                            Document(
                                page_content=content,
                                metadata={
                                    "kb_id": entry.get("id"),
                                    "category": entry.get("category"),
                                    "source": "knowledge_base.json",
                                    "match_type": "knowledge_base",
                                },
                            )
                        )
                        if len(docs) >= self.k:
                            break
            except Exception:
                pass

        return docs[: self.k]

    @staticmethod
    def _row_to_doc(row: sqlite3.Row, match_type: str) -> Document:
        num = int(row["number"])
        text = (
            f"Kural #{num} ({row['adhikaram_en']} / {row['adhikaram_ta']})\n"
            f"{row['line1_ta']}\n{row['line2_ta']}\n"
            f"Meaning (Ta): {row['meaning_mu_va']}\n"
            f"Translation (En): {row['translation_en']}\n"
            f"Explanation (En): {row['explanation_en']}"
        )
        return Document(
            page_content=text,
            metadata={
                "kural_number": num,
                "division_id": int(row["division_id"]),
                "adhikaram_id": int(row["adhikaram_id"]),
                "source": "thirukkural.db",
                "match_type": match_type,
            },
        )


def build_langchain_retrieval_chain(
    db_path: str = "data/thirukkural.db",
    kb_path: str = "seed_data/knowledge_base.json",
    k: int = 15,
):
    """Build a LangChain RunnableLambda chain grounding queries against read-only SQLite + KB."""
    retriever = ThirukkuralSqliteRetriever(db_path=db_path, kb_path=kb_path, k=k)

    def _format_grounded(payload: Dict[str, Any]) -> Dict[str, Any]:
        query = payload["query"]
        age = payload.get("age", "adult")
        docs = retriever.invoke(query)
        if age == "kids":
            docs = [d for d in docs if d.metadata.get("division_id") != 3]
        return {
            "query": query,
            "age": age,
            "doc_count": len(docs),
            "cited_kurals": [
                d.metadata["kural_number"] for d in docs if "kural_number" in d.metadata
            ],
            "context_preview": "\n---\n".join(d.page_content for d in docs[:2]),
            "documents": docs,
        }

    return RunnableLambda(_format_grounded)


def resolve_binary(name: str) -> str:
    """Locate prebuilt Rust binary in `/var/tmp/kural-build/release` or `target/release`."""
    candidates = [
        Path(f"/var/tmp/kural-build/release/{name}"),
        Path(f"target/release/{name}"),
    ]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    raise FileNotFoundError(
        f"Binary '{name}' not found in /var/tmp/kural-build/release or target/release"
    )


def run_rust_eval_runnable(
    ai_cli_bin: Optional[str] = None,
    config_path: Optional[str] = None,
) -> RunnableLambda:
    """Wrap `ai_cli eval` inside a LangChain RunnableLambda returning parsed JSON summary."""

    def _invoke(params: Dict[str, Any]) -> Dict[str, Any]:
        cli = ai_cli_bin or resolve_binary("ai_cli")
        dataset = str(params["dataset"])
        out_json = str(params["out_json"])
        max_p95 = str(params.get("max_p95_ms", 35.0))
        cmd = [
            cli,
            "eval",
            "--dataset",
            dataset,
            "--out",
            out_json,
            "--max-p95-ms",
            max_p95,
        ]
        if params.get("models_dir"):
            cmd.extend(["--models-dir", str(params["models_dir"])])
        if params.get("db"):
            cmd.extend(["--db", str(params["db"])])
        if config_path or params.get("config"):
            cmd.extend(["--config", str(config_path or params["config"])])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"ai_cli eval failed ({proc.returncode}): {proc.stdout}\n{proc.stderr}"
            )
        return json.loads(Path(out_json).read_text(encoding="utf-8"))

    return RunnableLambda(_invoke)


def run_reranker_tune_runnable(kural_lab_bin: Optional[str] = None) -> RunnableLambda:
    """Wrap `kural-lab train-reranker` in a LangChain RunnableLambda for repeatable offline tuning."""

    def _tune(params: Dict[str, Any]) -> Dict[str, Any]:
        lab = kural_lab_bin or resolve_binary("kural-lab")
        out_onnx = str(params.get("out_onnx", "/tmp/reranker_v120.onnx"))
        epochs = str(params.get("epochs", 40))
        max_slates = str(params.get("max_train_slates", 6000))
        cmd = [
            lab,
            "train-reranker",
            "--epochs",
            epochs,
            "--max-train-slates",
            max_slates,
            "--out-onnx",
            out_onnx,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"kural-lab train-reranker failed ({proc.returncode}): {proc.stdout}\n{proc.stderr}"
            )
        return {"out_onnx": out_onnx, "stdout": proc.stdout}

    return RunnableLambda(_tune)


if __name__ == "__main__":
    chain = build_langchain_retrieval_chain()
    sample = chain.invoke({"query": "Explain Kural 50 virtue", "age": "adult"})
    print(
        json.dumps(
            {
                "query": sample["query"],
                "doc_count": sample["doc_count"],
                "cited_kurals": sample["cited_kurals"],
            },
            ensure_ascii=False,
        )
    )
