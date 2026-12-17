# Thiruvalluvar AI — Pure-Rust Evaluation & Training Lab (`eval_lab/` + `crates/kural-lab`)

> **Strict Package Isolation:** `eval_lab/` datasets/artifacts and `crates/kural-lab/` are strictly host/developer-only Pure-Rust tooling for golden evaluation, contrastive `model2vec` / INT8 reranker training, and LangSmith Cloud trace synchronization. Nothing in `eval_lab/` or `kural-lab` is ever included in `.deb` or `.pkg.tar.zst` shipping packages.

## Quick Verification
```bash
cargo test -p kural-lab --offline
cargo run --release --offline -p kural-lab -- status
eval_lab/.venv/bin/pytest -v eval_lab/tests/
```

## LangChain + Dual-Layer Eval + LangSmith Sync (`eval_lab/*.py`)
- Create isolated venv (never installed in system Python or shipped packages):
```bash
uv venv --seed --python 3.12 eval_lab/.venv
eval_lab/.venv/bin/pip install -r eval_lab/requirements.txt
```
- Generate ~440-case dev/holdout suite & run Layer A/B evaluation:
```bash
eval_lab/.venv/bin/python eval_lab/build_golden_v2.py
eval_lab/.venv/bin/python eval_lab/run_dual_eval.py
```
- Dry-run trace + eval sync (no network/API key):
```bash
eval_lab/.venv/bin/python eval_lab/sync_langsmith.py --summary eval_lab/eval_summary_v1.2.0.json --mock
```
- Live LangSmith sync (keys read strictly from environment variables, never from files):
```bash
LANGSMITH_TRACING=true LANGSMITH_API_KEY="lsv2_..." LANGSMITH_WORKSPACE_ID="ws_..." \
  eval_lab/.venv/bin/python eval_lab/sync_langsmith.py --traces ~/.local/share/raspi-thiruvalluvar/rag_traces.jsonl --summary eval_lab/eval_summary_v1.2.0.json
```

## Pure-Rust Pipeline Commands (`crates/kural-lab`)
- **Build / verify 380-case golden evaluation suite:**
```bash
cargo run --release --offline -p kural-lab -- golden-build --out eval_lab/datasets/golden_eval_v1.jsonl
```
- **Build leak-free contrastive corpus (`eval_lab/train/artifacts/`):**
```bash
cargo run --release --offline -p kural-lab -- build-corpus
```
- **Fine-tune Model2Vec INT8 embeddings (Candle CPU + STE QAT):**
```bash
cargo run --release --offline -p kural-lab -- finetune
```
- **Train Stage-2 INT8 ONNX reranker (`models/reranker/reranker_int8.onnx`):**
```bash
cargo run --release --offline -p kural-lab -- train-reranker --epochs 40 --max-train-slates 6000
```
- **Run Golden Parity Evaluation (+ optional LangSmith REST upload via `.env`):**
```bash
cp -n eval_lab/.env.example eval_lab/.env
cargo run --release --offline -p kural-lab -- eval-parity --dataset eval_lab/datasets/golden_eval_v1.jsonl --max-p95-ms 35
```
When `LANGCHAIN_TRACING_V2=true` and `LANGSMITH_API_KEY` are configured in `eval_lab/.env`, `kural-lab eval-parity` also forwards parity summary metrics directly to LangSmith Cloud (`LANGSMITH_ENDPOINT`, overrideable for self-hosted Docker) using `reqwest`.
