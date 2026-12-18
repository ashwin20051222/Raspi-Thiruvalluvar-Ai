//! `ai_cli` — Phase 4 benchmark & utility CLI for `kural-ai`.
//!
//! # Commands
//! - `download` — print offline model asset locations & `scripts/download_fast_models.sh` helper
//! - `benchmark` — run latency benchmarks (`AgeClassifier`, `SemanticExplainer`, and optional STT)
//! - `transcribe <wav>` — transcribe a 16-kHz mono PCM WAV file via `SpeechEngine`
//! - `synthesize <text>` — synthesize speech to WAV via `SpeechEngine` (`Piper` or `espeak-ng`)
#![forbid(unsafe_code)]

use std::f32::consts::PI;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{CommandFactory, Parser, Subcommand};
use kural_ai::{
    AgeClassifier, COUPLET_PAUSE_MS, LlamaServerGuard, LlmRequest, LocalLlmClient,
    SemanticExplainer, SpeechEngine, TtsEngine, discover_llama_server_bin, discover_llm_gguf_model,
    evaluate_golden_dataset, extract_vocal_tract_features, has_piper_vits_model, load_eval_cases,
    parse_wav_pcm_mono_i16, patch_piper_onnx_dir,
};
use kural_audio::{CapturedAudio, PcmChunk};
use kural_core::{
    AgeAiConfig, AgeGroup, AiConfig, AppConfig, Language, Scholar, build_artifact_manifest,
    verify_models_startup,
};
use kural_db::KuralDb;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Parser)]
#[command(
    name = "ai_cli",
    about = "Thiruvalluvar AI — Phase 4 vocal-tract, semantic explainer & speech CLI",
    version
)]
struct Cli {
    /// Verify offline Tamil + English TTS (backend, sample rate, samples, peak <= 0.90) and write `/tmp/kural_check_{ta,en}.wav`.
    #[arg(long)]
    tts_check: bool,
    /// Models directory for `--tts-check` (default: from config.toml / `models`).
    #[arg(long, alias = "model-dir")]
    models_dir: Option<PathBuf>,
    #[command(subcommand)]
    command: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print expected offline model layout under `models/` and download helper command.
    Download,
    /// Calibrate the Voice Age AI on live mic captures or WAV files (prints f0/F1-F3/VTL/probs).
    CalibrateAge {
        /// Path to workspace config.toml (default: auto-detect).
        #[arg(long)]
        config: Option<PathBuf>,
        /// Calibration options: --count N --expect TIER --wav PATH --json PATH --max-secs N.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Run Phase 4 latency benchmarks for AgeClassifier, SemanticExplainer, and optional STT.
    Benchmark {
        /// Path to workspace config.toml (default: auto-detect).
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Transcribe a 16-kHz mono WAV file using `SpeechEngine`.
    Transcribe {
        /// Path to a 16-kHz mono PCM WAV file.
        wav: PathBuf,
        /// Language: `en` or `ta` (default: en).
        #[arg(long, default_value = "en")]
        lang: String,
        /// Models directory (default: from config.toml or `models`).
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
    /// Synthesize text to a WAV file using `SpeechEngine` (Piper VITS or `espeak-ng` fallback).
    Synthesize {
        /// Text to speak (UTF-8, English or Tamil; split lines on newline for couplet pause).
        text: String,
        /// Language: `en` or `ta` (default: en).
        #[arg(long, default_value = "en")]
        lang: String,
        /// Output WAV file path (omit to write WAV bytes to stdout).
        #[arg(long, short)]
        output: Option<PathBuf>,
        /// Speech rate factor (default: 1.0).
        #[arg(long, default_value_t = 1.0)]
        speed: f32,
        /// Models directory (default: from config.toml or `models`).
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
    /// Patch raw Piper `.onnx` files in-place with Sherpa-ONNX metadata_props and `tokens.txt`.
    PatchPiperOnnx {
        /// Directory containing Piper `.onnx` + `.onnx.json` model files.
        dir: PathBuf,
    },
    /// Verify `models/manifest.json` / `SHA256SUMS` + SQLite `db_meta`, or generate `manifest.json`.
    VerifyManifest {
        /// Models directory to inspect (default: workspace/config `models`).
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Optional SQLite corpus DB path to verify/record alongside models.
        #[arg(long)]
        db: Option<PathBuf>,
        /// Write `manifest.json` in `models_dir` with computed SHA-256 digests and attributions.
        #[arg(long)]
        write_manifest: bool,
    },
    /// Run golden retrieval, OOS guardrail, citation grounding, and p95 latency evaluation.
    Eval {
        /// Path to JSONL golden evaluation dataset (`eval_lab/datasets/*.jsonl`).
        #[arg(long)]
        dataset: PathBuf,
        /// Optional JSON output path for detailed summary and per-case results.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Path to SQLite corpus DB (defaults via workspace config).
        #[arg(long)]
        db: Option<PathBuf>,
        /// Path to models directory containing `embeddings/` (defaults via workspace config).
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Path to config.toml (default: auto-detect).
        #[arg(long)]
        config: Option<PathBuf>,
        /// Fail non-zero if semantic p95 latency (ms) exceeds this threshold.
        #[arg(long)]
        max_p95_ms: Option<f64>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.tts_check {
        return cmd_tts_check(cli.models_dir);
    }
    let Some(command) = cli.command else {
        Cli::command().print_help()?;
        println!();
        anyhow::bail!("missing subcommand or --tts-check flag");
    };
    match command {
        Cmd::Download => cmd_download(),
        Cmd::CalibrateAge { config, args } => {
            let opts = kural_ai::parse_calibration_args(&args)
                .map_err(|e| anyhow::anyhow!("{e}\n{}", kural_ai::CALIBRATION_USAGE))?;
            let (cfg, _root) = load_config(config)?;
            let code = kural_ai::execute_calibration_cli(&cfg, &opts);
            if code != 0 {
                std::process::exit(code);
            }
            Ok(())
        }
        Cmd::Benchmark { config } => cmd_benchmark(config),
        Cmd::Transcribe {
            wav,
            lang,
            model_dir,
        } => cmd_transcribe(&wav, &lang, model_dir),
        Cmd::Synthesize {
            text,
            lang,
            output,
            speed,
            model_dir,
        } => cmd_synthesize(&text, &lang, output.as_deref(), speed, model_dir),
        Cmd::PatchPiperOnnx { dir } => cmd_patch_piper_onnx(&dir),
        Cmd::VerifyManifest {
            models_dir,
            db,
            write_manifest,
        } => cmd_verify_manifest(models_dir, db, write_manifest),
        Cmd::Eval {
            dataset,
            out,
            db,
            models_dir,
            config,
            max_p95_ms,
        } => cmd_eval(&dataset, out.as_deref(), db, models_dir, config, max_p95_ms),
    }
}

fn cmd_eval(
    dataset_path: &Path,
    out_path: Option<&Path>,
    db_override: Option<PathBuf>,
    models_dir_override: Option<PathBuf>,
    config_path: Option<PathBuf>,
    max_p95_ms: Option<f64>,
) -> Result<()> {
    let (cfg, root) = load_config(config_path)?;
    let db_path = db_override.unwrap_or_else(|| resolve_from_root(&root, &cfg.paths.kural_db));
    let models_dir =
        models_dir_override.unwrap_or_else(|| resolve_from_root(&root, &cfg.paths.models_dir));

    let db = KuralDb::open_with_models_dir(&db_path, &models_dir)
        .with_context(|| format!("opening corpus DB {}", db_path.display()))?;
    let cases = load_eval_cases(dataset_path)
        .with_context(|| format!("loading eval cases {}", dataset_path.display()))?;
    let summary = evaluate_golden_dataset(&db, &cfg.ai, &cases)?;

    println!("=== Thiruvalluvar AI Golden Eval Summary ===");
    println!("  Dataset              : {}", dataset_path.display());
    println!(
        "  Total cases          : {} (retrieval={})",
        summary.total_cases, summary.retrieval_cases
    );
    println!("  Embeddings loaded    : {}", summary.embeddings_loaded);
    println!(
        "  Recall@1 / @3 / @15  : {:.3} / {:.3} / {:.3}",
        summary.recall_at_1, summary.recall_at_3, summary.recall_at_15
    );
    println!("  MRR@10               : {:.3}", summary.mrr_at_10);
    println!(
        "  Citation grounding   : {:.3}",
        summary.citation_grounding_rate
    );
    println!(
        "  OOS P / R / F1       : {:.3} / {:.3} / {:.3}",
        summary.oos_precision, summary.oos_recall, summary.oos_f1
    );
    println!("  Age-tier accuracy    : {:.3}", summary.age_tier_accuracy);
    println!(
        "  Latency (exact p50)  : {:.2} ms | semantic p50/p95/p99: {:.2} / {:.2} / {:.2} ms",
        summary.exact_p50_ms,
        summary.semantic_p50_ms,
        summary.semantic_p95_ms,
        summary.semantic_p99_ms
    );

    if let Some(out) = out_path {
        if let Some(parent) = out.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(out, serde_json::to_string_pretty(&summary)?)?;
        println!("  Saved JSON report    : {}", out.display());
    }

    if let Some(limit_ms) = max_p95_ms {
        anyhow::ensure!(
            summary.semantic_p95_ms <= limit_ms,
            "semantic p95 {:.2} ms exceeded latency gate {:.2} ms",
            summary.semantic_p95_ms,
            limit_ms
        );
    }
    Ok(())
}

fn cmd_verify_manifest(
    models_dir_override: Option<PathBuf>,
    db_override: Option<PathBuf>,
    write_manifest: bool,
) -> Result<()> {
    let root = find_workspace_root();
    let cfg = load_config(None).ok().map(|(c, _)| c).unwrap_or_default();
    let models_dir =
        models_dir_override.unwrap_or_else(|| resolve_from_root(&root, &cfg.paths.models_dir));
    let db_path = db_override.unwrap_or_else(|| resolve_from_root(&root, &cfg.paths.kural_db));
    let db_opt = db_path.is_file().then_some(db_path.as_path());

    if write_manifest {
        let generated_at = format!(
            "{}Z",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
        );
        let manifest = build_artifact_manifest(&models_dir, db_opt, generated_at, "1330-v1".into())
            .with_context(|| format!("building manifest for {}", models_dir.display()))?;
        let out_path = models_dir.join("manifest.json");
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&out_path, serde_json::to_string_pretty(&manifest)?)?;
        println!(
            "Wrote {} ({} artifacts, {} attributions)",
            out_path.display(),
            manifest.artifacts.len(),
            manifest.attributions.len()
        );
        return Ok(());
    }

    if let Some(db) = db_opt {
        let opened = KuralDb::open(db).with_context(|| format!("opening {}", db.display()))?;
        let meta = opened.metadata_map()?;
        println!(
            "db_meta governance: schema_version={}, corpus_sha256={}",
            meta.get("governance_schema_version")
                .map(String::as_str)
                .unwrap_or("missing"),
            meta.get("corpus_sha256")
                .map(String::as_str)
                .unwrap_or("missing"),
        );
    }

    match verify_models_startup(&models_dir, db_opt)? {
        Some(report) => {
            println!(
                "Manifest verified={} checked={} missing_required={} mismatched={} missing_optional={}",
                report.verified,
                report.checked_count,
                report.missing_required.len(),
                report.mismatched.len(),
                report.missing_optional.len()
            );
            anyhow::ensure!(report.verified, "manifest verification failed: {report:?}");
        }
        None => {
            println!(
                "No manifest.json or SHA256SUMS found under {} (pass --write-manifest to generate).",
                models_dir.display()
            );
        }
    }
    Ok(())
}

fn cmd_patch_piper_onnx(dir: &Path) -> Result<()> {
    let patched = patch_piper_onnx_dir(dir)?;
    if patched.is_empty() {
        println!(
            "All Piper ONNX models under '{}' already have Sherpa-ONNX metadata and tokens.txt.",
            dir.display()
        );
    } else {
        for path in &patched {
            println!("Patched: {}", path.display());
        }
    }
    Ok(())
}

fn cmd_tts_check(models_dir_override: Option<PathBuf>) -> Result<()> {
    let models_dir = resolve_models_dir(models_dir_override);
    let mut engine = TtsEngine::new(&models_dir, Language::Tamil, &AiConfig::default())?;

    let checks = [
        (
            Language::Tamil,
            "ta",
            "அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு",
            Path::new("/tmp/kural_check_ta.wav"),
        ),
        (
            Language::English,
            "en",
            "As all letters begin with A, so the world begins with God.",
            Path::new("/tmp/kural_check_en.wav"),
        ),
    ];

    for (lang, code, text, out_path) in checks {
        engine.ensure_language(lang)?;
        let backend = engine.tts_backend_name();
        if has_piper_vits_model(&models_dir, lang) {
            anyhow::ensure!(
                backend == "sherpa-vits",
                "expected 'sherpa-vits' backend for '{code}' under '{}', got '{backend}'",
                models_dir.display()
            );
        }

        let (tx, mut rx) = mpsc::channel::<PcmChunk>(16);
        let cancel = CancellationToken::new();
        let drain = std::thread::spawn(move || while rx.blocking_recv().is_some() {});
        let collected = engine
            .synthesize_streaming_collecting(&[text], lang, 1.0, &cancel, &tx)?
            .with_context(|| format!("empty TTS synthesis output for '{code}'"))?;
        drop(tx);
        let _ = drain.join();

        let (samples, sample_rate) = collected;
        anyhow::ensure!(!samples.is_empty(), "zero audio samples for '{code}'");
        anyhow::ensure!(
            sample_rate > 0,
            "invalid sample rate {sample_rate} for '{code}'"
        );

        let peak = samples
            .iter()
            .map(|&s| (f32::from(s) / 32767.0).abs())
            .fold(0.0_f32, f32::max);
        anyhow::ensure!(peak.is_finite(), "non-finite peak for '{code}'");
        anyhow::ensure!(
            peak <= 0.90,
            "peak {peak:.4} exceeded 0.90 ceiling for '{code}'"
        );

        let wav_bytes = encode_wav_mono_i16(&samples, sample_rate);
        std::fs::write(out_path, &wav_bytes)
            .with_context(|| format!("writing check WAV '{}'", out_path.display()))?;

        println!(
            "[{code}] backend={backend} sample_rate={sample_rate} samples={} peak={peak:.4} -> {}",
            samples.len(),
            out_path.display()
        );
    }

    Ok(())
}

fn cmd_download() -> Result<()> {
    println!("Offline Phase 4 model layout under models/:");
    println!("  models/llm/         -> Qwen3.5-2B-Q4_K_M.gguf (+ bundled llama-server binary)");
    println!("  models/vad/         -> silero_vad.onnx");
    println!(
        "  models/stt_en/      -> sherpa-onnx-whisper-tiny.en INT8 (tiny.en-encoder.int8.onnx, tiny.en-decoder.int8.onnx, tiny.en-tokens.txt)"
    );
    println!("  models/stt_ta/      -> indicconformer-ta int8 (model.int8.onnx + tokens.txt)");
    println!("  models/tts/en/      -> vits-piper-en_US-lessac-medium (.onnx + .onnx.json)");
    println!("  models/tts/ta/      -> vits-mms-tam/ (model.onnx + tokens.txt)");
    println!(
        "  models/embeddings/  -> potion-multilingual-128M-int8 (optional corpus search embeddings)"
    );
    println!();
    println!("Run: bash scripts/download_fast_models.sh");
    Ok(())
}

fn cmd_benchmark(config_path: Option<PathBuf>) -> Result<()> {
    let (cfg, workspace_root) = load_config(config_path)?;
    println!("=== Phase 4 Offline Latency Benchmarks ===\n");

    benchmark_age_classifier(&cfg.age_ai);
    benchmark_semantic_explainer(&cfg, &workspace_root)?;
    benchmark_local_llm(&cfg, &workspace_root);
    benchmark_stt_if_present(&cfg, &workspace_root);
    benchmark_tts_if_present(&cfg, &workspace_root);

    Ok(())
}

fn benchmark_local_llm(cfg: &AppConfig, workspace_root: &Path) {
    let models_dir = resolve_from_root(workspace_root, &cfg.paths.models_dir);
    let server_bin = discover_llama_server_bin(&models_dir, &cfg.ai);
    let gguf_model = discover_llm_gguf_model(&models_dir, &cfg.ai);

    println!("Local LLM runtime (bundled llama-server + Qwen3.5-2B-Q4_K_M):");
    println!(
        "  llama-server bin : {}",
        server_bin
            .as_ref()
            .map_or_else(|| "absent".to_string(), |p| p.display().to_string())
    );
    println!(
        "  GGUF model       : {}",
        gguf_model
            .as_ref()
            .map_or_else(|| "absent".to_string(), |p| p.display().to_string())
    );

    if let (Some(_bin), Some(_gguf)) = (&server_bin, &gguf_model)
        && cfg.ai.llm_auto_spawn
    {
        let mut guard = LlamaServerGuard::start_if_configured(&models_dir, &cfg.ai);
        std::thread::sleep(std::time::Duration::from_millis(1200));
        let client = LocalLlmClient::new(cfg.ai.clone());
        let cancel = CancellationToken::new();
        if let Ok(rt) = tokio::runtime::Runtime::new() {
            match rt.block_on(client.stream_answer(
                &LlmRequest {
                    query: "Explain Kural 1 briefly.".to_string(),
                    lang: Language::English,
                    age: AgeGroup::Youth,
                    seed_kural: Some(1),
                    grounded_kurals: Vec::new(),
                },
                &cancel,
                None,
            )) {
                Ok(ans) => {
                    println!(
                        "  Live Qwen3.5 SSE : ttft_ms={}, first_sentence_ms={}, total_ms={}, tokens={}, tok_s={:.2}\n",
                        ans.metrics.ttft_ms,
                        ans.metrics.first_sentence_ms,
                        ans.metrics.total_ms,
                        ans.metrics.tokens_generated,
                        ans.metrics.tokens_per_sec
                    );
                    if let Some(ref mut g) = guard {
                        g.shutdown();
                    }
                    return;
                }
                Err(err) => {
                    println!(
                        "  Live endpoint    : unavailable ({err}); measuring loopback SSE overhead"
                    );
                }
            }
        }
        if let Some(ref mut g) = guard {
            g.shutdown();
        }
    }

    // Loopback SSE client overhead baseline when GGUF / llama-server is not yet bundled on host.
    let Ok(listener) = std::net::TcpListener::bind("127.0.0.1:0") else {
        println!("  Loopback SSE     : bind failed\n");
        return;
    };
    let Ok(addr) = listener.local_addr() else {
        return;
    };
    let srv_thread = std::thread::spawn(move || {
        use std::io::{Read, Write as _};
        if let Ok((mut stream, _)) = listener.accept() {
            let mut req_buf = [0u8; 4096];
            let _ = stream.read(&mut req_buf);
            let mut body = String::from(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            );
            for tok in [
                "Virtue ",
                "is ",
                "the ",
                "highest ",
                "wealth. ",
                "Kindness ",
                "guides ",
                "every ",
                "noble ",
                "life.",
            ] {
                body.push_str(&format!(
                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{tok}\"}}}}]}}\n\n"
                ));
            }
            body.push_str("data: [DONE]\n\n");
            let _ = stream.write_all(body.as_bytes());
            let _ = stream.flush();
        }
    });

    let mut bench_ai = cfg.ai.clone();
    bench_ai.llm_endpoint = format!("http://{addr}/v1/chat/completions");
    let client = LocalLlmClient::new(bench_ai);
    let cancel = CancellationToken::new();
    if let Ok(rt) = tokio::runtime::Runtime::new() {
        match rt.block_on(client.stream_answer(
            &LlmRequest {
                query: "Explain Kural 1".to_string(),
                lang: Language::English,
                age: AgeGroup::Youth,
                seed_kural: Some(1),
                grounded_kurals: Vec::new(),
            },
            &cancel,
            None,
        )) {
            Ok(ans) => {
                println!(
                    "  SSE client bench : ttft_ms={}, first_sentence_ms={}, total_ms={}, tokens={}, client_tok_s={:.1} (mock loopback; awaiting Phase 5/7 GGUF)\n",
                    ans.metrics.ttft_ms,
                    ans.metrics.first_sentence_ms,
                    ans.metrics.total_ms,
                    ans.metrics.tokens_generated,
                    ans.metrics.tokens_per_sec
                );
            }
            Err(err) => {
                println!("  SSE client bench : failed ({err})\n");
            }
        }
    }
    let _ = srv_thread.join();
}

fn benchmark_age_classifier(age_cfg: &AgeAiConfig) {
    let clf = AgeClassifier::new(age_cfg.clone());
    let speech = synthesize_glottal_vowel_signal(115.0, [500.0, 1500.0, 2500.0], 2000);
    let cap = CapturedAudio {
        samples_16k: speech.clone(),
        speech_only_16k: speech.clone(),
        pre_roll_noise_16k: Vec::new(),
        voiced_ms: 2000,
        snr_db: 25.0,
        clipping_ratio: 0.0,
        rms_level: 0.08,
    };

    let _ = clf.classify(&cap);
    const ITERS: u32 = 30;
    let t0 = Instant::now();
    for _ in 0..ITERS {
        let _ = clf.classify(&cap);
    }
    let mean_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(ITERS);

    let t1 = Instant::now();
    for _ in 0..ITERS {
        let _ = extract_vocal_tract_features(&speech, &[], age_cfg);
    }
    let feat_ms = t1.elapsed().as_secs_f64() * 1000.0 / f64::from(ITERS);

    println!("AgeClassifier (2 s adult-male synthetic vowel):");
    println!("  Mean classify() latency : {mean_ms:.2} ms ({ITERS} iters)");
    println!("  Mean features() latency : {feat_ms:.2} ms");
    println!("  Release target          : < 30 ms (<= 50 ms gate)\n");
}

fn benchmark_semantic_explainer(cfg: &AppConfig, workspace_root: &Path) -> Result<()> {
    let db_path = resolve_from_root(workspace_root, &cfg.paths.kural_db);
    if !db_path.is_file() {
        println!(
            "SemanticExplainer benchmark skipped: database not found at {}\n",
            db_path.display()
        );
        return Ok(());
    }

    let models_dir = resolve_from_root(workspace_root, &cfg.paths.models_dir);
    let db = KuralDb::open_with_models_dir(&db_path, &models_dir)
        .with_context(|| format!("opening KuralDb at {}", db_path.display()))?;
    let emb_loaded = db.embeddings_loaded();
    let explainer = SemanticExplainer::new(db, cfg.ai.clone());

    let explain_queries = [
        (1_u16, AgeGroup::Kids, Language::Tamil, Scholar::MuVa),
        (
            395_u16,
            AgeGroup::Adult,
            Language::English,
            Scholar::Parimel,
        ),
    ];
    let t0 = Instant::now();
    for (num, age, lang, scholar) in explain_queries {
        let ans = explainer.explain_kural(num, age, lang, scholar)?;
        assert!(!ans.out_of_scope);
    }
    let explain_mean = t0.elapsed().as_secs_f64() * 1000.0 / (explain_queries.len() as f64);

    let qa_queries: [(&str, Option<u16>); 4] = [
        ("What does Kural 1 mean?", None),
        ("Explain friendship in Thirukkural", None),
        ("What is 42 * 10?", Some(1)),
        ("Who is Thiruvalluvar?", None),
    ];
    let mut ask_latencies_ms = Vec::with_capacity(qa_queries.len() * 5);
    for _ in 0..5 {
        for &(q, seed) in &qa_queries {
            let t = Instant::now();
            let _ = explainer.ask_question(q, AgeGroup::Youth, Language::English, seed)?;
            ask_latencies_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        }
    }
    ask_latencies_ms.sort_by(f64::total_cmp);
    let p99_idx = ((ask_latencies_ms.len() as f64 * 0.99).ceil() as usize)
        .saturating_sub(1)
        .min(ask_latencies_ms.len().saturating_sub(1));
    let mean_ask: f64 = ask_latencies_ms.iter().sum::<f64>() / (ask_latencies_ms.len() as f64);

    println!("SemanticExplainer (embeddings_loaded={emb_loaded}):");
    println!("  explain_kural() mean : {explain_mean:.2} ms");
    println!("  ask_question() mean  : {mean_ask:.2} ms");
    println!(
        "  ask_question() p99   : {:.2} ms",
        ask_latencies_ms[p99_idx]
    );
    println!("  Release target       : < 15 ms (<= 20 ms p99 gate)\n");
    Ok(())
}

fn benchmark_stt_if_present(cfg: &AppConfig, workspace_root: &Path) {
    let models_dir = resolve_from_root(workspace_root, &cfg.paths.models_dir);
    let Ok(mut engine) = SpeechEngine::new(&models_dir, Language::English, &cfg.ai) else {
        println!("STT benchmark skipped: SpeechEngine failed to initialize\n");
        return;
    };

    let sample = vec![0.0_f32; 16_000];
    for lang in [Language::English, Language::Tamil] {
        if engine.ensure_language(lang).is_err() || !engine.stt_loaded() {
            println!(
                "STT benchmark ({lang}): model absent under {}/stt_*",
                models_dir.display()
            );
            continue;
        }
        match engine.transcribe_timed(&sample, lang) {
            Ok(out) => {
                println!(
                    "STT benchmark ({lang}) 1 s frame : stt_latency_ms={} (target <= 300 ms)",
                    out.latency_ms
                );
            }
            Err(err) => {
                println!("STT benchmark ({lang}) failed: {err}");
            }
        }
    }
}

fn benchmark_tts_if_present(cfg: &AppConfig, workspace_root: &Path) {
    let models_dir = resolve_from_root(workspace_root, &cfg.paths.models_dir);
    let Ok(mut engine) = SpeechEngine::new(&models_dir, Language::English, &cfg.ai) else {
        println!("TTS benchmark skipped: SpeechEngine failed to initialize\n");
        return;
    };

    let samples = [
        (
            Language::English,
            "As all letters begin with A, so the world begins with God.",
        ),
        (Language::Tamil, "அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு"),
    ];
    for (lang, text) in samples {
        if engine.ensure_language(lang).is_err() || !engine.tts_loaded() {
            println!(
                "TTS benchmark ({lang}): backend unavailable under {}/tts",
                models_dir.display()
            );
            continue;
        }
        let (tx, mut rx) = mpsc::channel::<PcmChunk>(16);
        let cancel = CancellationToken::new();
        let drain = std::thread::spawn(move || while rx.blocking_recv().is_some() {});
        let res = engine.synthesize_streaming_collecting_timed(&[text], lang, 1.0, &cancel, &tx);
        drop(tx);
        let _ = drain.join();
        match res {
            Ok((_pcm, metrics)) => {
                println!(
                    "TTS benchmark ({lang}) [{}]: tts_first_chunk_ms={}, tts_total_ms={}",
                    engine.tts_backend_name(),
                    metrics.first_chunk_ms,
                    metrics.total_ms
                );
            }
            Err(err) => {
                println!("TTS benchmark ({lang}) failed: {err}");
            }
        }
    }
}

fn cmd_transcribe(wav: &Path, lang_str: &str, model_dir: Option<PathBuf>) -> Result<()> {
    let lang = parse_language(lang_str);
    let models_dir = resolve_models_dir(model_dir);
    let wav_bytes =
        std::fs::read(wav).with_context(|| format!("reading WAV file: {}", wav.display()))?;
    let (pcm_i16, sr) = parse_wav_pcm_mono_i16(&wav_bytes)?;
    anyhow::ensure!(
        sr == 16_000,
        "expected 16000 Hz WAV for STT input, got {sr} Hz"
    );
    let samples_f32: Vec<f32> = pcm_i16.iter().map(|&s| f32::from(s) / 32768.0).collect();

    let mut engine = SpeechEngine::new(&models_dir, lang, &kural_core::AiConfig::default())?;
    let t0 = Instant::now();
    let transcript = engine.transcribe(&samples_f32, lang)?;
    println!("Transcript : {transcript}");
    println!("Latency    : {:.1} ms", t0.elapsed().as_secs_f64() * 1000.0);
    Ok(())
}

fn cmd_synthesize(
    text: &str,
    lang_str: &str,
    output: Option<&Path>,
    speed: f32,
    model_dir: Option<PathBuf>,
) -> Result<()> {
    let lang = parse_language(lang_str);
    let models_dir = resolve_models_dir(model_dir);
    let mut engine = SpeechEngine::new(&models_dir, lang, &kural_core::AiConfig::default())?;

    let chunks_owned: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let (tx, mut rx) = mpsc::channel::<PcmChunk>(32);
    let cancel = CancellationToken::new();
    let collector = std::thread::spawn(move || {
        let mut all_samples: Vec<i16> = Vec::new();
        let mut sample_rate_hz = 22_050_u32;
        while let Some(chunk) = rx.blocking_recv() {
            sample_rate_hz = chunk.sample_rate_hz;
            all_samples.extend_from_slice(&chunk.samples);
        }
        (all_samples, sample_rate_hz)
    });

    let t0 = Instant::now();
    let synth_res = engine.synthesize_streaming(&chunks_owned, lang, speed, &cancel, &tx);
    drop(tx);
    let (all_samples, sample_rate_hz) = collector
        .join()
        .unwrap_or_else(|_| (Vec::new(), 22_050_u32));
    synth_res?;

    let wav_bytes = encode_wav_mono_i16(&all_samples, sample_rate_hz);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    match output {
        Some(path) => {
            std::fs::write(path, &wav_bytes)
                .with_context(|| format!("writing WAV file: {}", path.display()))?;
            println!(
                "Synthesized {} samples ({} Hz, gap={} ms) in {:.1} ms -> {}",
                all_samples.len(),
                sample_rate_hz,
                COUPLET_PAUSE_MS,
                elapsed_ms,
                path.display()
            );
        }
        None => {
            std::io::stdout()
                .write_all(&wav_bytes)
                .context("writing WAV bytes to stdout")?;
        }
    }
    Ok(())
}

fn encode_wav_mono_i16(samples: &[i16], sample_rate_hz: u32) -> Vec<u8> {
    let data_bytes = u32::try_from(samples.len() * 2).unwrap_or(u32::MAX);
    let riff_size = data_bytes.saturating_add(36);
    let byte_rate = sample_rate_hz.saturating_mul(2);

    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2_u16.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

fn synthesize_glottal_vowel_signal(f0_hz: f32, formants: [f32; 3], duration_ms: usize) -> Vec<f32> {
    let len = (16_000 * duration_ms) / 1000;
    let bws = [75.0_f32, 110.0, 150.0];
    let mut y1 = [0.0_f32; 3];
    let mut y2 = [0.0_f32; 3];
    let mut a1 = [0.0_f32; 3];
    let mut a2 = [0.0_f32; 3];
    for i in 0..3 {
        let r = (-PI * bws[i] / 16_000.0).exp();
        let theta = 2.0 * PI * formants[i] / 16_000.0;
        a1[i] = -2.0 * r * theta.cos();
        a2[i] = r * r;
    }

    let mut phase = 0.0_f32;
    let inc = f0_hz / 16_000.0;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        phase += inc;
        let pulse = if phase >= 1.0 {
            phase -= 1.0;
            1.0
        } else {
            0.0
        };
        let mut x = pulse;
        for i in 0..3 {
            let y = x - a1[i] * y1[i] - a2[i] * y2[i];
            y2[i] = y1[i];
            y1[i] = y;
            x = y;
        }
        out.push((x * 0.04).clamp(-0.8, 0.8));
    }
    out
}

fn parse_language(raw: &str) -> Language {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ta" | "tamil" => Language::Tamil,
        _ => Language::English,
    }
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
    PathBuf::from(".")
}

fn load_config(path: Option<PathBuf>) -> Result<(AppConfig, PathBuf)> {
    let cfg_path = path.unwrap_or_else(|| find_workspace_root().join("config.toml"));
    let root = cfg_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    let cfg = AppConfig::load(Some(&cfg_path))
        .with_context(|| format!("loading config: {}", cfg_path.display()))?;
    Ok((cfg, root))
}

fn resolve_from_root(root: &Path, rel: &Path) -> PathBuf {
    if rel.is_absolute() {
        rel.to_path_buf()
    } else {
        root.join(rel)
    }
}

fn resolve_models_dir(override_dir: Option<PathBuf>) -> PathBuf {
    override_dir.unwrap_or_else(|| find_workspace_root().join("models"))
}
