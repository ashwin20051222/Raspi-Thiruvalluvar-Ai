#!/usr/bin/env python3
"""Secondary local Arch Linux RTX 2050 (4 GB VRAM, 24 GB RAM) QLoRA smoke-test script.

Purpose:
    Validates end-to-end training dynamics on your local laptop GPU using a strict
    4 GB VRAM budget (`load_in_4bit=True`, `max_seq_length=512`, `batch_size=1`,
    `r=8`, `grad_accum=8`) before running the full 200K+ corpus on Google Colab L4/T4.

Usage:
    # Zero-dependency dry run (works with system Python):
    python3 training/train_local_rtx2050.py --dry-run

    # Real 4-bit QLoRA smoke training (inside venv with requirements-local-rtx2050.txt):
    python3 training/train_local_rtx2050.py --max-steps 40
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_JSONL = REPO_ROOT / "training" / "output" / "smoke" / "train.jsonl"
DEFAULT_VAL_JSONL = REPO_ROOT / "training" / "output" / "smoke" / "val.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "training" / "work" / "rtx2050_smoke"
DEFAULT_MODEL = "unsloth/Qwen3.5-2B"


def _detect_gpu_via_nvidia_smi() -> tuple[str, int] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return parts[0], int(parts[1])
    except Exception:
        return None


def _count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    count = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                count += 1
    if count == 0:
        raise ValueError(f"JSONL file is empty: {path}")
    return count


def _format_messages_non_thinking(tokenizer, messages: list[dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        return text.replace("<think>\n\n</think>\n\n", "").replace("<think></think>", "")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local RTX 2050 (4 GB VRAM) 4-bit QLoRA smoke test for Qwen3.5-2B."
    )
    parser.add_argument("--base-model", default=DEFAULT_MODEL)
    parser.add_argument("--train-jsonl", type=Path, default=DEFAULT_TRAIN_JSONL)
    parser.add_argument("--val-jsonl", type=Path, default=DEFAULT_VAL_JSONL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument(
        "--export-gguf",
        action="store_true",
        help="Export Q4_K_M GGUF after smoke training (requires Unsloth).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate JSONL paths, hardware VRAM profile, and hyperparameters without training.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    train_rows = _count_jsonl_rows(args.train_jsonl)
    val_rows = _count_jsonl_rows(args.val_jsonl)
    gpu_info = _detect_gpu_via_nvidia_smi()
    gpu_label = f"{gpu_info[0]} ({gpu_info[1]} MiB VRAM)" if gpu_info else "CPU / GPU not detected"

    config_summary = {
        "base_model": args.base_model,
        "gpu": gpu_label,
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "max_seq_length": args.max_seq_length,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "max_steps": args.max_steps,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "enable_thinking": False,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "out_dir": str(args.out_dir),
        "export_gguf": bool(args.export_gguf),
    }

    print("[train_local_rtx2050] Configuration summary:")
    for k, v in config_summary.items():
        print(f"  {k}: {v}")

    if args.dry_run:
        print("[train_local_rtx2050] Dry-run validation PASSED.")
        return 0

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        print(
            "[train_local_rtx2050] Missing ML dependency for live training "
            f"({exc}).\nCreate a venv and install training/requirements-local-rtx2050.txt, "
            "or run with --dry-run / use Google Colab (training/colab_finetune_qwen35_2b.ipynb).",
            file=sys.stderr,
        )
        return 2

    if not torch.cuda.is_available():
        print("[train_local_rtx2050] ERROR: CUDA GPU required for 4-bit QLoRA smoke run.", file=sys.stderr)
        return 2

    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    # Prefer Unsloth when available inside the local venv; otherwise fall back cleanly to PEFT+BnB
    unsloth_model = None
    try:
        from unsloth import FastLanguageModel

        unsloth_model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.base_model,
            max_seq_length=args.max_seq_length,
            dtype=compute_dtype,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            unsloth_model,
            r=args.lora_r,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_alpha=args.lora_alpha,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=42,
        )
    except ImportError:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
        model = prepare_model_for_kbit_training(model)
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_ds = load_dataset(
        "json",
        data_files={"train": str(args.train_jsonl), "validation": str(args.val_jsonl)},
    )

    def _to_text(batch):
        texts = [_format_messages_non_thinking(tokenizer, msgs) for msgs in batch["messages"]]
        return {"text": texts}

    ds = raw_ds.map(_to_text, batched=True, remove_columns=raw_ds["train"].column_names)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sft_cfg = SFTConfig(
        output_dir=str(args.out_dir / "checkpoints"),
        max_seq_length=args.max_seq_length,
        dataset_text_field="text",
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        logging_steps=5,
        save_steps=max(10, args.max_steps // 2),
        eval_strategy="steps",
        eval_steps=max(10, args.max_steps // 2),
        fp16=not use_bf16,
        bf16=use_bf16,
        optim="paged_adamw_8bit",
        warmup_steps=5,
        seed=42,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        args=sft_cfg,
    )
    trainer.train()
    adapter_dir = args.out_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"[train_local_rtx2050] Smoke LoRA adapter saved to {adapter_dir}")

    if args.export_gguf:
        if unsloth_model is None:
            print(
                "[train_local_rtx2050] WARN: --export-gguf requires Unsloth; skipping local GGUF conversion.",
                file=sys.stderr,
            )
        else:
            gguf_dir = args.out_dir / "gguf"
            model.save_pretrained_gguf(str(gguf_dir), tokenizer, quantization_method="q4_k_m")
            print(f"[train_local_rtx2050] Exported Q4_K_M GGUF to {gguf_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
