# Raspi Thiruvalluvar — Isolated Fine-Tuning Workspace (`training/`)

This directory is **strictly excluded** from all shipping Rust crates (`crates/*`) and from Arch Linux `.pkg.tar.zst` and Raspberry Pi `.deb` packages.

## Quick Architecture Summary
- **Base Model**: [`unsloth/Qwen3.5-2B`](https://huggingface.co/unsloth/Qwen3.5-2B) in **non-thinking mode** (`enable_thinking=False`, zero `<think>` tags)
- **Quantized Export**: `Qwen3.5-2B-Q4_K_M.gguf` (matches Phase 4 `llama-server` discovery order)
- **Primary Training Target**: **Google Colab L4 (24 GB VRAM)** (`bf16` LoRA, `load_in_4bit=False`, `r=16`, `lora_alpha=32`, `max_seq_length=1024`) with automatic **Colab T4 (16 GB VRAM)** `fp16` + 4-bit QLoRA fallback inside `200 compute units/month`
- **Secondary Local Smoke Target**: **Arch Linux RTX 2050 (4 GB VRAM, 24 GB RAM)** via `train_local_rtx2050.py` (`max_seq_length=512`, `batch_size=1`, `load_in_4bit=True`)

---

## 1. Single-Command Dataset Build (Full Corpus or Fast Smoke)

`training/build_dataset.py` automatically merges:
1. All `*.json` / `*.jsonl` files inside `training_datasets/`:
   - `thirukkural_kids_teens_adults_qa_en.json` (`Kids`, `Teenagers` → `Youth`, `Adults` → `Adult`)
   - `thirukkural_kids_teens_adults_qa_ta.json` (`குழந்தைகள்` → `Kids`, `பதின்ம வயதினர்` → `Youth`, `பெரியவர்கள்` → `Adult`)
   - `thirukkural_qa_dataset_english.json`
   - `thirukkural_qa_dataset_tamil.json`
   - Plus **any future JSON/JSONL file** dropped into `training_datasets/` or passed via `--extra-qa-json <path>`
2. Read-only `data/thirukkural.db` (`1,330 × 3` Kids/Youth/Adult × TA/EN, `2×` upsampled in `train` only)
3. `seed_data/knowledge_base.json` (`45` bilingual entries, `3×` upsampled in `train` only)
4. Curated bilingual boundary & non-existent Kural grounding examples

```bash
# Full production corpus (98% train / 2% stratified val, zero cross-split leakage)
python3 training/build_dataset.py --full --out-dir training/output/full

# Fast smoke slice (500 stratified rows per JSON + DB + KB)
python3 training/build_dataset.py --max-per-json 500 --out-dir training/output/smoke

# Retrain with an additional external 50K+ Q&A JSON later (single command):
python3 training/build_dataset.py --full --extra-qa-json /path/to/new_qa.json --out-dir training/output/full

# Verify dataset invariants (Rust prompt parity, 0% overlap, zero <think>/markdown/emojis):
python3 training/verify_gguf.py --check-dataset training/output/full/train.jsonl training/output/full/val.jsonl
```

---

## 2. Google Colab L4 / T4 Fine-Tuning & Drive GGUF Export (`Qwen3.5-2B-Q4_K_M.gguf`)

1. Upload `training/output/full/train.jsonl` and `training/output/full/val.jsonl` to Google Drive under:
   `MyDrive/raspi-thiruvalluvar-training/data/`
2. Open `training/colab_finetune_qwen35_2b.ipynb` in Google Colab and select **L4 GPU** (recommended: native `bf16` LoRA, ~2–3 hrs, ~5–7 compute units) or **T4 GPU** (automatic `fp16` + 4-bit QLoRA fallback).
3. Run all cells top to bottom:
   - Mounts Google Drive and saves checkpoints every `500` steps under `MyDrive/raspi-thiruvalluvar-training/checkpoints/` (auto-resumes if interrupted).
   - Verifies 6 bilingual × 3-tier prompts with `enable_thinking=False`.
   - Exports `MyDrive/raspi-thiruvalluvar-training/export/Qwen3.5-2B-Q4_K_M.gguf` + `SHA256SUMS`.
   - Optional Hugging Face Hub push is disabled by default (`HF_PUSH_ENABLED = False`).

---

## 3. Deploying & Verifying the Fine-Tuned `Q4_K_M` GGUF Locally / On Pi 4B

Copy the exported `Qwen3.5-2B-Q4_K_M.gguf` into `models/llm/Qwen3.5-2B-Q4_K_M.gguf`:

```bash
# Optional live endpoint verification against running llama-server on loopback:
python3 training/verify_gguf.py --endpoint http://127.0.0.1:8088/v1/chat/completions

# Local Arch Linux RTX 2050 (4 GB VRAM) dry-run & smoke training:
python3 training/train_local_rtx2050.py --dry-run
```
