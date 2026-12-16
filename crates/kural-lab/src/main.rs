#![forbid(unsafe_code)]
//! CLI entry point for the pure-Rust `kural-lab` evaluation and training harness.

use anyhow::Result;
use clap::{Parser, Subcommand};
use kural_lab::corpus::build_contrastive_corpus;
use kural_lab::finetune::{FinetuneConfig, train_and_export};
use kural_lab::golden::{run_parity_eval, write_golden_v1};
use kural_lab::reranker_train::{RerankerTrainConfig, train_and_export_reranker};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    name = "kural-lab",
    about = "Pure-Rust offline evaluation, contrastive embedding fine-tuning, INT8 reranker training, and LangSmith sync"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<LabCommand>,
}

#[derive(Subcommand)]
enum LabCommand {
    /// Inspect module readiness.
    Status,
    /// Generate/validate the 380-case `golden_eval_v1.jsonl` dataset against canonical JSON.
    GoldenBuild {
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run `ai_cli eval` parity evaluation and optional LangSmith REST trace upload.
    EvalParity {
        #[arg(long)]
        dataset: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        ai_cli: Option<PathBuf>,
        #[arg(long)]
        models_dir: Option<PathBuf>,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        max_p95_ms: Option<f64>,
    },
    /// Build leak-free contrastive corpus (`train_pairs.jsonl`, `val_pairs.jsonl`, `oos_negatives.jsonl`).
    BuildCorpus {
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        emb_dir: Option<PathBuf>,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Contrastively fine-tune Model2Vec INT8 embeddings on CPU via Candle + STE QAT.
    Finetune {
        #[arg(long)]
        base_emb_dir: Option<PathBuf>,
        #[arg(long)]
        artifacts_dir: Option<PathBuf>,
        #[arg(long)]
        out_emb_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 9)]
        epochs: usize,
        #[arg(long, default_value_t = 192)]
        batch_size: usize,
        #[arg(long, default_value_t = 0.16)]
        lr: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Train the Stage-2 INT8 ONNX reranker on CPU via Candle and export `reranker_int8.onnx`.
    TrainReranker {
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        models_dir: Option<PathBuf>,
        #[arg(long)]
        artifacts_dir: Option<PathBuf>,
        #[arg(long)]
        out_onnx: Option<PathBuf>,
        #[arg(long, default_value_t = 40)]
        epochs: usize,
        #[arg(long, default_value_t = 6000)]
        max_train_slates: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

fn find_workspace_root() -> PathBuf {
    let mut d = std::env::current_dir().unwrap_or_default();
    for _ in 0..6 {
        if d.join("config.toml").is_file() {
            return d;
        }
        if !d.pop() {
            break;
        }
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from("."))
}

fn default_db_path(root: &Path) -> PathBuf {
    let local = root.join("data/thirukkural.db");
    if local.is_file() {
        return local;
    }
    let sys = PathBuf::from("/usr/share/thiruvalluvar-ai/data/thirukkural.db");
    if sys.is_file() { sys } else { local }
}

fn default_emb_dir(root: &Path) -> PathBuf {
    let local = root.join("models/embeddings");
    if local.join("model.safetensors").is_file() {
        return local;
    }
    let sys = PathBuf::from("/usr/share/thiruvalluvar-ai/models/embeddings");
    if sys.is_dir() { sys } else { local }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let root = find_workspace_root();
    match cli.command.unwrap_or(LabCommand::Status) {
        LabCommand::Status => {
            println!(
                "kural-lab pure-Rust pipeline ready (root={})",
                root.display()
            );
        }
        LabCommand::GoldenBuild { out } => {
            let out_path =
                out.unwrap_or_else(|| root.join("eval_lab/datasets/golden_eval_v1.jsonl"));
            let by_slice = write_golden_v1(&root, &out_path)?;
            println!(
                "Wrote golden dataset to {}: {}",
                out_path.display(),
                serde_json::to_string_pretty(&by_slice)?
            );
        }
        LabCommand::EvalParity {
            dataset,
            out,
            ai_cli,
            models_dir,
            db,
            max_p95_ms,
        } => {
            let ds =
                dataset.unwrap_or_else(|| root.join("eval_lab/datasets/seed_golden_stub.jsonl"));
            let out_path =
                out.unwrap_or_else(|| std::env::temp_dir().join("thiruvalluvar_eval_parity.json"));
            let (summary, logged) = run_parity_eval(
                &root,
                &ds,
                &out_path,
                ai_cli.as_deref(),
                models_dir.as_deref(),
                db.as_deref(),
                max_p95_ms,
            )?;
            println!(
                "Parity OK: total={} R@1={:.3} R@3={:.3} MRR@10={:.3} OOS_F1={:.3} p95={:.2}ms langsmith_logged={logged}",
                summary.total_cases,
                summary.recall_at_1,
                summary.recall_at_3,
                summary.mrr_at_10,
                summary.oos_f1,
                summary.semantic_p95_ms
            );
        }
        LabCommand::BuildCorpus {
            db,
            emb_dir,
            out_dir,
            seed,
        } => {
            let db_p = db.unwrap_or_else(|| default_db_path(&root));
            let emb_p = emb_dir.unwrap_or_else(|| default_emb_dir(&root));
            let out_p = out_dir.unwrap_or_else(|| root.join("eval_lab/train/artifacts"));
            let stats = build_contrastive_corpus(&db_p, &emb_p, &out_p, &root, seed)?;
            println!("{}", serde_json::to_string_pretty(&stats)?);
        }
        LabCommand::Finetune {
            base_emb_dir,
            artifacts_dir,
            out_emb_dir,
            epochs,
            batch_size,
            lr,
            seed,
        } => {
            let base = base_emb_dir.unwrap_or_else(|| default_emb_dir(&root));
            let art = artifacts_dir.unwrap_or_else(|| root.join("eval_lab/train/artifacts"));
            let out = out_emb_dir.unwrap_or_else(|| root.join("models/embeddings"));
            let cfg = FinetuneConfig {
                epochs,
                batch_size,
                lr,
                seed,
                ..Default::default()
            };
            let report = train_and_export(&base, &art, &out, &cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        LabCommand::TrainReranker {
            db,
            models_dir,
            artifacts_dir,
            out_onnx,
            epochs,
            max_train_slates,
            seed,
        } => {
            let db_p = db.unwrap_or_else(|| default_db_path(&root));
            let m_dir = models_dir.unwrap_or_else(|| root.join("models"));
            let art = artifacts_dir.unwrap_or_else(|| root.join("eval_lab/train/artifacts"));
            let onnx_p = out_onnx.unwrap_or_else(|| m_dir.join("reranker/reranker_int8.onnx"));
            let cfg = RerankerTrainConfig {
                epochs,
                max_train_slates,
                seed,
                ..Default::default()
            };
            let report = train_and_export_reranker(&db_p, &m_dir, &art, &onnx_p, &cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }
    Ok(())
}
