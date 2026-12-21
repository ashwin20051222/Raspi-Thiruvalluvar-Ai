//! Offline vocal-tract Voice Age AI, 3-level Semantic Kural Explainer, Sherpa VAD, and bilingual STT/TTS.
//!
//! # Crate layout
//!
//! | Module | Public export | Latency |
//! |--------|---------------|---------|
//! | [`age`] | [`AgeClassifier`], [`AgeClassificationReport`], [`VocalTractFeatures`], [`extract_vocal_tract_features`] | `< 30 ms` |
//! | [`explainer`] | [`SemanticExplainer`] | `< 15 ms` |
//! | [`vad`] | [`SherpaSileroVad`] | streaming |
//! | [`stt`] | [`EnSttFiles`], [`TaSttFiles`], file discovery helpers | offline |
//! | [`tts`] | [`SpeechEngine`], [`COUPLET_PAUSE_MS`], WAV/prose helpers | offline |
//! | [`error`] | [`AiError`] | — |
//!
//! All modules are **100 % offline** (zero runtime network calls, zero Python).
#![forbid(unsafe_code)]

mod age;
mod age_calibration;
mod error;
mod eval;
mod explainer;
pub mod guardrail;
mod llm;
pub mod reranker;
#[cfg(not(feature = "sherpa"))]
mod sherpa_stub;
#[cfg(feature = "sherpa")]
mod stt;
mod telemetry;
#[cfg(feature = "sherpa")]
mod tts;
#[cfg(feature = "sherpa")]
mod vad;

pub use age::{
    AgeClassificationReport, AgeClassifier, VocalTractFeatures, extract_vocal_tract_features,
};
pub use age_calibration::{
    CALIBRATION_USAGE, CalibrationFeatures, CalibrationOptions, CalibrationReport, CalibrationRow,
    CalibrationSummary, analyze_capture, captured_audio_from_samples, execute_calibration_cli,
    parse_calibration_args, parse_tier, permissive_config, render_summary, render_table,
    run_age_calibration, summarize,
};
pub use error::AiError;
pub use eval::{
    EvalCase, EvalCaseResult, EvalSlice, EvalSummary, SliceSummary, compute_eval_summary,
    evaluate_golden_dataset, load_eval_cases,
};
pub use explainer::SemanticExplainer;
pub use guardrail::{
    CORRUPT_OUTPUT_NOTICE_EN, CORRUPT_OUTPUT_NOTICE_TA, GroundedContextValidation,
    GuardrailDecision, GuardrailStage, InputGuardrailResult, KIDS_INBAM_REDIRECT_EN,
    KIDS_INBAM_REDIRECT_TA, OutputGuardrailResult, UNSAFE_INPUT_REDIRECT_EN,
    UNSAFE_INPUT_REDIRECT_TA, check_input, compose_verified_fallback, validate_grounded_context,
    validate_output,
};
pub use llm::{
    GroundedKuralContext, LlamaServerGuard, LlmAnswer, LlmRequest, LlmSentenceChunker,
    LlmStreamMetrics, LocalLlmClient, ThinkTagStripper, build_chat_completion_payload,
    build_system_prompt, discover_llama_server_bin, discover_llm_gguf_model,
};
pub use reranker::{
    RERANKER_FEATURE_DIM, RERANKER_MODEL_REL_PATH, RerankCorpusCache, Stage2Reranker,
    extract_reranker_features, extract_reranker_features_cached, to_phonetic_skeleton,
};
#[cfg(not(feature = "sherpa"))]
pub use sherpa_stub::{
    BilingualRun, CLAUSE_PAUSE_MS, COUPLET_PAUSE_MS, CollectedTtsAudio, EnSttFiles, LINE_PAUSE_MS,
    SENTENCE_PAUSE_MS, SherpaSileroVad, SpeechEngine, SttTranscription, TaSttFiles,
    TimedTtsCollection, TtsEngine, TtsSynthMetrics, VITS_LENGTH_SCALE_ENGLISH,
    VITS_LENGTH_SCALE_TAMIL, VITS_NOISE_SCALE, VITS_NOISE_W, compute_tts_model_fingerprint,
    detect_text_language, discover_en_stt_files, discover_ta_stt_files, has_piper_vits_model,
    normalize_spoken_text, parse_wav_pcm_mono_i16, patch_piper_onnx_dir, segment_bilingual_runs,
    split_tts_sentences,
};
#[cfg(feature = "sherpa")]
pub use stt::{EnSttFiles, TaSttFiles, discover_en_stt_files, discover_ta_stt_files};
pub use telemetry::{
    RagQueryDiagnostics, RagTraceSpan, StageLatencies, TraceSinkHandle, current_utc_rfc3339,
    next_trace_id, parse_trace_span_json, scrub_pii,
};
#[cfg(feature = "sherpa")]
pub use tts::{
    BilingualRun, CLAUSE_PAUSE_MS, COUPLET_PAUSE_MS, CollectedTtsAudio, LINE_PAUSE_MS,
    SENTENCE_PAUSE_MS, SpeechEngine, SttTranscription, TimedTtsCollection, TtsEngine,
    TtsSynthMetrics, VITS_LENGTH_SCALE_ENGLISH, VITS_LENGTH_SCALE_TAMIL, VITS_NOISE_SCALE,
    VITS_NOISE_W, compute_tts_model_fingerprint, detect_text_language, has_piper_vits_model,
    normalize_spoken_text, parse_wav_pcm_mono_i16, patch_piper_onnx_dir, segment_bilingual_runs,
    split_tts_sentences,
};
#[cfg(feature = "sherpa")]
pub use vad::SherpaSileroVad;
