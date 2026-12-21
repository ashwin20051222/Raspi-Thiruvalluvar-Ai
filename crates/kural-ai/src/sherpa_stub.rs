//! Pure-Rust fallback stubs compiled ONLY when the `sherpa` Cargo feature is disabled
//! (for offline Android MVP APK builds where prebuilt `sherpa-onnx` `.so` libs are not linked).
//! Desktop and Raspberry Pi builds keep `sherpa` enabled by default and never compile this file.

use crate::AiError;
use kural_audio::{AudioError, PcmChunk, VadBackend};
use kural_core::{AiConfig, AudioConfig, Language};
use std::path::{Path, PathBuf};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Pause injected between Thirukkural Adi 1 and Adi 2 (matches `tts.rs`).
pub const COUPLET_PAUSE_MS: u32 = 290;
/// Pause injected between newline-separated lines (matches `tts.rs`).
pub const LINE_PAUSE_MS: u32 = 220;
/// Pause injected at clause boundaries (matches `tts.rs`).
pub const CLAUSE_PAUSE_MS: u32 = 160;
/// Pause injected after terminal sentences (matches `tts.rs`).
pub const SENTENCE_PAUSE_MS: u32 = 450;

pub const VITS_NOISE_SCALE: f32 = 0.62;
pub const VITS_NOISE_W: f32 = 0.78;
pub const VITS_LENGTH_SCALE_TAMIL: f32 = 1.02;
pub const VITS_LENGTH_SCALE_ENGLISH: f32 = 1.00;

/// Discovered English STT model file bundle (unused when built without `sherpa`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnSttFiles {
    pub encoder_path: PathBuf,
    pub decoder_path: PathBuf,
    pub tokens_path: PathBuf,
}

/// Discovered Tamil STT model file bundle (unused when built without `sherpa`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaSttFiles {
    pub model_path: PathBuf,
    pub tokens_path: PathBuf,
}

#[must_use]
pub fn discover_en_stt_files(_models_dir: &Path) -> Option<EnSttFiles> {
    None
}

#[must_use]
pub fn discover_ta_stt_files(_models_dir: &Path) -> Option<TaSttFiles> {
    None
}

/// Stub Silero VAD returning `Ok(None)` so `kural-audio` uses the Pure-Rust `EnergyZcrVad`.
#[derive(Debug)]
pub struct SherpaSileroVad;

impl SherpaSileroVad {
    pub fn try_load(
        _models_dir: &Path,
        _audio_cfg: &AudioConfig,
        _ai_cfg: &AiConfig,
    ) -> Result<Option<Self>, AiError> {
        Ok(None)
    }
}

impl VadBackend for SherpaSileroVad {
    fn reset(&mut self) {}

    fn speech_probability(&mut self, _frame_512_16k: &[f32]) -> Result<f32, AudioError> {
        Ok(0.0)
    }
}

/// Timed speech-to-text transcription output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SttTranscription {
    pub text: String,
    pub latency_ms: u64,
}

/// Latency telemetry collected during streaming TTS synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TtsSynthMetrics {
    pub first_chunk_ms: u64,
    pub total_ms: u64,
}

/// Stitched mono `i16` PCM samples alongside playback sample rate in Hz.
pub type CollectedTtsAudio = (Vec<i16>, u32);

/// Stitched optional TTS PCM output paired with streaming latency metrics.
pub type TimedTtsCollection = (Option<CollectedTtsAudio>, TtsSynthMetrics);

/// Script-tagged segment produced by [`segment_bilingual_runs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BilingualRun {
    pub lang: Language,
    pub text: String,
}

#[must_use]
pub fn detect_text_language(text: &str, fallback: Language) -> Language {
    let mut ta = 0_usize;
    let mut en = 0_usize;
    for ch in text.chars() {
        if ('\u{0B80}'..='\u{0BFF}').contains(&ch) && !('\u{0BE6}'..='\u{0BEF}').contains(&ch) {
            ta += 1;
        } else if ch.is_ascii_alphabetic() {
            en += 1;
        }
    }
    if ta > 0 && ta >= en {
        Language::Tamil
    } else if en > 0 {
        Language::English
    } else {
        fallback
    }
}

#[must_use]
pub fn normalize_spoken_text(raw: &str, _lang: Language) -> String {
    raw.trim().to_string()
}

#[must_use]
pub fn split_tts_sentences(text: &str) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        Vec::new()
    } else {
        vec![trimmed.to_string()]
    }
}

#[must_use]
pub fn segment_bilingual_runs(text: &str, default_lang: Language) -> Vec<BilingualRun> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        Vec::new()
    } else {
        vec![BilingualRun {
            lang: detect_text_language(trimmed, default_lang),
            text: trimmed.to_string(),
        }]
    }
}

pub fn parse_wav_pcm_mono_i16(_wav_bytes: &[u8]) -> Result<(Vec<i16>, u32), AiError> {
    Err(AiError::ModelLoad(
        "Built without sherpa-onnx speech support".to_string(),
    ))
}

#[must_use]
pub fn has_piper_vits_model(_models_dir: &Path, _lang: Language) -> bool {
    false
}

pub fn patch_piper_onnx_dir(_dir: &Path) -> Result<Vec<PathBuf>, AiError> {
    Ok(Vec::new())
}

#[must_use]
pub fn compute_tts_model_fingerprint(_models_dir: &Path, _lang: Language) -> u64 {
    0
}

/// Offline fallback `SpeechEngine` used when built without the `sherpa` feature.
pub struct SpeechEngine;

pub type TtsEngine = SpeechEngine;

impl SpeechEngine {
    pub fn new(
        _models_dir: &Path,
        _initial_lang: Language,
        _ai_cfg: &AiConfig,
    ) -> Result<Self, AiError> {
        Ok(Self)
    }

    #[must_use]
    pub fn stt_loaded(&self) -> bool {
        false
    }

    #[must_use]
    pub fn tts_loaded(&self) -> bool {
        false
    }

    #[must_use]
    pub fn tts_backend_name(&self) -> &'static str {
        "unavailable"
    }

    #[must_use]
    pub fn active_tts_model_fingerprint(&self) -> u64 {
        0
    }

    pub fn ensure_language(&mut self, _lang: Language) -> Result<(), AiError> {
        Ok(())
    }

    pub fn transcribe_timed(
        &mut self,
        _samples_16k: &[f32],
        _lang: Language,
    ) -> Result<SttTranscription, AiError> {
        Err(AiError::ModelLoad(
            "On-device STT is not bundled in this Android MVP build".to_string(),
        ))
    }

    pub fn transcribe_secondary_stt(
        &mut self,
        _samples_16k: &[f32],
        _alt_lang: Language,
    ) -> Result<Option<SttTranscription>, AiError> {
        Ok(None)
    }

    pub fn synthesize_streaming_collecting_timed(
        &mut self,
        _chunks: &[&str],
        _lang: Language,
        _speed: f32,
        _cancel: &CancellationToken,
        _pcm_tx: &mpsc::Sender<PcmChunk>,
    ) -> Result<TimedTtsCollection, AiError> {
        Ok((
            None,
            TtsSynthMetrics {
                first_chunk_ms: 0,
                total_ms: 0,
            },
        ))
    }

    pub fn synthesize_sentence_stream_collecting_timed(
        &mut self,
        sentence_rx: std::sync::mpsc::Receiver<String>,
        _lang: Language,
        _speed: f32,
        _cancel: &CancellationToken,
        _pcm_tx: &mpsc::Sender<PcmChunk>,
    ) -> Result<TimedTtsCollection, AiError> {
        while sentence_rx.try_recv().is_ok() {}
        Ok((
            None,
            TtsSynthMetrics {
                first_chunk_ms: 0,
                total_ms: 0,
            },
        ))
    }
}
