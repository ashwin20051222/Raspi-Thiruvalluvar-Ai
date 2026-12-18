use crate::AiError;
use kural_core::{AiConfig, Language, normalize_nfc_trimmed};
use sherpa_onnx::{
    OfflineNemoEncDecCtcModelConfig, OfflineRecognizer, OfflineRecognizerConfig,
    OfflineWhisperModelConfig, OnlineRecognizer, OnlineRecognizerConfig,
    OnlineTransducerModelConfig,
};
use std::ffi::CString;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

const STT_SAMPLE_RATE_HZ: i32 = 16_000;
const STT_FEATURE_DIM: i32 = 80;
/// Leading silence prepended to offline STT buffers (250 ms at 16 kHz) so initial syllables
/// are never clipped on abrupt speech onset.
pub(crate) const OFFLINE_STT_LEADING_SILENCE_SAMPLES: usize = 4_000;
/// Trailing silence appended to offline STT buffers (500 ms at 16 kHz) so final syllables
/// flush cleanly.
pub(crate) const OFFLINE_STT_TRAILING_SILENCE_SAMPLES: usize = 8_000;
/// Leading silence prepended to legacy streaming English Zipformer buffers (900 ms at 16 kHz) so
/// the encoder's initial left-context warmup never swallows short commands.
pub(crate) const ONLINE_EN_STT_LEADING_SILENCE_SAMPLES: usize = 14_400;
/// Trailing silence appended to legacy streaming English Zipformer buffers (800 ms at 16 kHz) so
/// the transducer's lookahead chunk flushes the final word completely.
pub(crate) const ONLINE_EN_STT_TRAILING_SILENCE_SAMPLES: usize = 12_800;
/// Extra tail padding frames passed to `OfflineWhisperModelConfig` (`0` = Sherpa-ONNX default
/// without multi-second repetition loops).
const WHISPER_TAIL_PADDINGS_FRAMES: i32 = 0;

/// Discovered ONNX artifacts for English ASR (offline Whisper or legacy streaming Zipformer).
///
/// For offline Whisper models, `joiner` is empty (`PathBuf::new()`); use [`Self::is_whisper`]
/// to distinguish offline Whisper from legacy streaming transducer layouts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnSttFiles {
    pub encoder: PathBuf,
    pub decoder: PathBuf,
    pub joiner: PathBuf,
    pub tokens: PathBuf,
}

impl EnSttFiles {
    /// Return `true` when the discovered artifacts represent an offline Whisper model
    /// (encoder + decoder + tokens, with an empty `joiner` path).
    #[must_use]
    pub fn is_whisper(&self) -> bool {
        self.joiner.as_os_str().is_empty()
    }
}

/// Discovered ONNX NeMo CTC artifacts for offline Tamil ASR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaSttFiles {
    pub model: PathBuf,
    pub tokens: PathBuf,
}

/// Active language-specific `sherpa-onnx` speech-to-text recognizer.
pub(crate) enum SttEngine {
    EnglishWhisper(OfflineRecognizer),
    EnglishTransducer(OnlineRecognizer),
    Tamil(OfflineRecognizer),
}

impl fmt::Debug for SttEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EnglishWhisper(_) => f.write_str("SttEngine::EnglishWhisper(..)"),
            Self::EnglishTransducer(_) => f.write_str("SttEngine::EnglishTransducer(..)"),
            Self::Tamil(_) => f.write_str("SttEngine::Tamil(..)"),
        }
    }
}

impl SttEngine {
    /// Transcribe a `16 kHz` mono PCM utterance into NFC-normalized trimmed text.
    pub(crate) fn transcribe(&mut self, samples_16k: &[f32]) -> Result<String, AiError> {
        if samples_16k.is_empty() {
            return Ok(String::new());
        }

        let cleaned = match self {
            Self::EnglishWhisper(rec) => {
                let padded = prepare_offline_stt_samples(samples_16k);
                let stream = rec.create_stream();
                stream.accept_waveform(STT_SAMPLE_RATE_HZ, &padded);
                rec.decode(&stream);
                let raw = stream.get_result().map(|r| r.text).unwrap_or_default();
                clean_whisper_transcript(&raw)
            }
            Self::EnglishTransducer(rec) => {
                let padded = prepare_online_en_stt_samples(samples_16k);
                let stream = rec.create_stream();
                stream.accept_waveform(STT_SAMPLE_RATE_HZ, &padded);
                stream.input_finished();
                while rec.is_ready(&stream) {
                    rec.decode(&stream);
                }
                rec.get_result(&stream)
                    .map(|r| normalize_nfc_trimmed(&r.text))
                    .unwrap_or_default()
            }
            Self::Tamil(rec) => {
                let padded = prepare_offline_stt_samples(samples_16k);
                let stream = rec.create_stream();
                stream.accept_waveform(STT_SAMPLE_RATE_HZ, &padded);
                rec.decode(&stream);
                stream
                    .get_result()
                    .map(|r| normalize_nfc_trimmed(&r.text))
                    .unwrap_or_default()
            }
        };

        Ok(cleaned)
    }
}

/// Strip Whisper bracket/parenthetical non-speech markers (e.g. `[BLANK_AUDIO]`,
/// `(speaking in foreign language)`), special tokens (`<|...|>`), and excess whitespace.
pub(crate) fn clean_whisper_transcript(raw: &str) -> String {
    let mut without_markers = String::with_capacity(raw.len());
    let chars: Vec<char> = raw.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        match chars[i] {
            '[' => {
                if let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == ']') {
                    i += rel_end + 2;
                    without_markers.push(' ');
                    continue;
                }
            }
            '(' => {
                if let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == ')') {
                    let inner: String = chars[i + 1..i + 1 + rel_end].iter().collect();
                    let whole_is_paren = without_markers.trim().is_empty()
                        && chars[i + 1 + rel_end + 1..]
                            .iter()
                            .all(|c| c.is_whitespace());
                    if whole_is_paren || is_whisper_noise_annotation(&inner) {
                        i += rel_end + 2;
                        without_markers.push(' ');
                        continue;
                    }
                }
            }
            '<' if i + 1 < chars.len() && chars[i + 1] == '|' => {
                if let Some(rel_end) = chars[i + 2..].windows(2).position(|w| w == ['|', '>']) {
                    i += rel_end + 4;
                    without_markers.push(' ');
                    continue;
                }
            }
            _ => {}
        }
        without_markers.push(chars[i]);
        i += 1;
    }

    let collapsed = without_markers
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let trimmed = normalize_nfc_trimmed(&collapsed);
    if trimmed.chars().all(|c| !c.is_alphanumeric()) {
        return String::new();
    }
    dedupe_repeated_whisper_loop(&trimmed)
}

fn fold_whisper_loop_word(w: &str) -> String {
    w.trim_matches(|c: char| !c.is_alphanumeric())
        .to_ascii_lowercase()
}

fn dedupe_repeated_whisper_loop(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < 6 {
        return text.to_string();
    }
    let folded: Vec<String> = words.iter().map(|w| fold_whisper_loop_word(w)).collect();
    for s in 0..words.len() {
        let rem = words.len() - s;
        if rem < 6 {
            break;
        }
        for p in 3..=(rem / 2) {
            if folded[s..s + p].iter().any(String::is_empty) {
                continue;
            }
            let first_repeat_matches = (0..p).all(|k| folded[s + k] == folded[s + p + k]);
            if !first_repeat_matches {
                continue;
            }
            let rest_all_cycle =
                (2 * p..rem).all(|offset| folded[s + offset] == folded[s + (offset % p)]);
            if rest_all_cycle {
                return words[..s + p].join(" ");
            }
        }
    }
    text.to_string()
}

fn is_whisper_noise_annotation(inner: &str) -> bool {
    let lower = inner.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return true;
    }
    const NOISE_KEYWORDS: &[&str] = &[
        "blank_audio",
        "blank audio",
        "no audio",
        "no speech",
        "silence",
        "silent",
        "inaudible",
        "unintelligible",
        "indistinct",
        "speaking in foreign",
        "foreign language",
        "music",
        "applause",
        "laughter",
        "laughing",
        "chuckle",
        "giggle",
        "cough",
        "sigh",
        "breath",
        "gasp",
        "groan",
        "grunt",
        "snort",
        "noise",
        "static",
        "buzz",
        "click",
        "hum",
        "beep",
        "ring",
        "bell",
        "throat",
        "mumble",
        "garbled",
        "whispering",
        "wind",
        "rain",
    ];
    NOISE_KEYWORDS.iter().any(|kw| lower.contains(kw))
}

fn pad_and_sanitize_stt_samples(
    samples_16k: &[f32],
    leading_silence: usize,
    trailing_silence: usize,
) -> Vec<f32> {
    let total_len = leading_silence + samples_16k.len() + trailing_silence;
    let mut padded = Vec::with_capacity(total_len);
    padded.resize(leading_silence, 0.0);
    padded.extend(
        samples_16k
            .iter()
            .map(|&s| if s.is_finite() { s } else { 0.0 }),
    );
    padded.resize(total_len, 0.0);
    padded
}

/// Sanitize non-finite samples and pad with `250 ms` leading (`4_000` samples) and `500 ms`
/// trailing (`8_000` samples) zero-silence for offline STT decoding (Whisper EN and NeMo CTC TA).
pub(crate) fn prepare_offline_stt_samples(samples_16k: &[f32]) -> Vec<f32> {
    pad_and_sanitize_stt_samples(
        samples_16k,
        OFFLINE_STT_LEADING_SILENCE_SAMPLES,
        OFFLINE_STT_TRAILING_SILENCE_SAMPLES,
    )
}

/// Sanitize non-finite samples and pad with `900 ms` leading (`14_400` samples) and `800 ms`
/// trailing (`12_800` samples) zero-silence for legacy streaming English Zipformer decoding.
pub(crate) fn prepare_online_en_stt_samples(samples_16k: &[f32]) -> Vec<f32> {
    pad_and_sanitize_stt_samples(
        samples_16k,
        ONLINE_EN_STT_LEADING_SILENCE_SAMPLES,
        ONLINE_EN_STT_TRAILING_SILENCE_SAMPLES,
    )
}

/// Discover English ASR files under `models_dir/stt_en/` or `models_dir/stt/en/`.
///
/// Prioritizes offline Whisper (`*encoder.int8.onnx` + `*decoder.int8.onnx` + `*tokens.txt`)
/// across all candidate directories before falling back to legacy streaming Zipformer transducers.
#[must_use]
pub fn discover_en_stt_files(models_dir: &Path) -> Option<EnSttFiles> {
    let dirs: Vec<PathBuf> = [models_dir.join("stt_en"), models_dir.join("stt").join("en")]
        .into_iter()
        .flat_map(|base| candidate_dirs(&base))
        .collect();

    dirs.iter()
        .find_map(|dir| find_en_whisper_in_dir(dir))
        .or_else(|| dirs.iter().find_map(|dir| find_en_transducer_in_dir(dir)))
}

/// Discover offline Tamil NeMo CTC files under `models_dir/stt_ta/` or `models_dir/stt/ta/`.
#[must_use]
pub fn discover_ta_stt_files(models_dir: &Path) -> Option<TaSttFiles> {
    [models_dir.join("stt_ta"), models_dir.join("stt").join("ta")]
        .into_iter()
        .flat_map(|base| candidate_dirs(&base))
        .find_map(|dir| find_ta_stt_in_dir(&dir))
}

/// Load the STT engine for `lang`, returning `Ok(None)` cleanly when model artifacts are absent.
pub(crate) fn load_stt_for_language(
    models_dir: &Path,
    lang: Language,
    ai_cfg: &AiConfig,
) -> Result<Option<SttEngine>, AiError> {
    let num_threads = ai_cfg.onnx_intra_threads.max(1);

    match lang {
        Language::English => {
            let Some(files) = discover_en_stt_files(models_dir) else {
                tracing::warn!(
                    %lang,
                    models_dir = %models_dir.display(),
                    "English STT model absent; offline voice transcription unavailable for language"
                );
                return Ok(None);
            };

            if files.is_whisper() {
                let mut cfg = OfflineRecognizerConfig::default();
                cfg.feat_config.sample_rate = STT_SAMPLE_RATE_HZ;
                cfg.feat_config.feature_dim = STT_FEATURE_DIM;
                cfg.model_config.whisper = OfflineWhisperModelConfig {
                    encoder: Some(path_to_c_safe_string(&files.encoder)?),
                    decoder: Some(path_to_c_safe_string(&files.decoder)?),
                    language: Some("en".into()),
                    task: Some("transcribe".into()),
                    tail_paddings: WHISPER_TAIL_PADDINGS_FRAMES,
                    ..Default::default()
                };
                cfg.model_config.tokens = Some(path_to_c_safe_string(&files.tokens)?);
                cfg.model_config.num_threads = num_threads;
                cfg.model_config.provider = Some("cpu".into());
                cfg.model_config.debug = false;
                cfg.decoding_method = Some("greedy_search".into());

                let rec = OfflineRecognizer::create(&cfg).ok_or_else(|| {
                    tracing::error!(
                        %lang,
                        encoder = %files.encoder.display(),
                        decoder = %files.decoder.display(),
                        tokens = %files.tokens.display(),
                        "English Whisper STT model failed to initialize"
                    );
                    AiError::ModelLoad(format!(
                        "failed to load English Whisper STT from '{}'",
                        files.encoder.display()
                    ))
                })?;
                return Ok(Some(SttEngine::EnglishWhisper(rec)));
            }

            let mut cfg = OnlineRecognizerConfig::default();
            cfg.feat_config.sample_rate = STT_SAMPLE_RATE_HZ;
            cfg.feat_config.feature_dim = STT_FEATURE_DIM;
            cfg.model_config.transducer = OnlineTransducerModelConfig {
                encoder: Some(path_to_c_safe_string(&files.encoder)?),
                decoder: Some(path_to_c_safe_string(&files.decoder)?),
                joiner: Some(path_to_c_safe_string(&files.joiner)?),
            };
            cfg.model_config.tokens = Some(path_to_c_safe_string(&files.tokens)?);
            cfg.model_config.num_threads = num_threads;
            cfg.model_config.provider = Some("cpu".into());
            cfg.model_config.debug = false;
            cfg.decoding_method = Some("modified_beam_search".into());
            cfg.max_active_paths = 4;
            cfg.enable_endpoint = false;

            let rec = OnlineRecognizer::create(&cfg).ok_or_else(|| {
                tracing::error!(
                    %lang,
                    encoder = %files.encoder.display(),
                    decoder = %files.decoder.display(),
                    joiner = %files.joiner.display(),
                    tokens = %files.tokens.display(),
                    "English Zipformer STT model failed to initialize"
                );
                AiError::ModelLoad(format!(
                    "failed to load English Zipformer STT from '{}'",
                    files.encoder.display()
                ))
            })?;
            Ok(Some(SttEngine::EnglishTransducer(rec)))
        }
        Language::Tamil => {
            let Some(files) = discover_ta_stt_files(models_dir) else {
                tracing::warn!(
                    %lang,
                    models_dir = %models_dir.display(),
                    "Tamil STT model absent; offline voice transcription unavailable for language"
                );
                return Ok(None);
            };

            let mut cfg = OfflineRecognizerConfig::default();
            cfg.feat_config.sample_rate = STT_SAMPLE_RATE_HZ;
            cfg.feat_config.feature_dim = STT_FEATURE_DIM;
            cfg.model_config.nemo_ctc = OfflineNemoEncDecCtcModelConfig {
                model: Some(path_to_c_safe_string(&files.model)?),
            };
            cfg.model_config.tokens = Some(path_to_c_safe_string(&files.tokens)?);
            cfg.model_config.num_threads = num_threads;
            cfg.model_config.provider = Some("cpu".into());
            cfg.model_config.debug = false;
            cfg.decoding_method = Some("greedy_search".into());

            let rec = OfflineRecognizer::create(&cfg).ok_or_else(|| {
                tracing::error!(
                    %lang,
                    model = %files.model.display(),
                    tokens = %files.tokens.display(),
                    "Tamil NeMo CTC STT model failed to initialize"
                );
                AiError::ModelLoad(format!(
                    "failed to load Tamil NeMo CTC STT from '{}'",
                    files.model.display()
                ))
            })?;
            Ok(Some(SttEngine::Tamil(rec)))
        }
    }
}

fn candidate_dirs(base: &Path) -> Vec<PathBuf> {
    if !base.is_dir() {
        return Vec::new();
    }
    let mut dirs = vec![base.to_path_buf()];
    if let Ok(entries) = fs::read_dir(base) {
        let mut subdirs: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        subdirs.sort();
        dirs.extend(subdirs);
    }
    dirs
}

fn sorted_files_in_dir(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    files
}

fn has_whisper_filename_hint(name_lower: &str) -> bool {
    name_lower.contains("whisper")
        || name_lower.starts_with("tiny.")
        || name_lower.starts_with("base.")
        || name_lower.starts_with("small.")
        || name_lower.starts_with("medium.")
        || name_lower.starts_with("large.")
        || name_lower.starts_with("turbo")
}

fn find_en_whisper_in_dir(dir: &Path) -> Option<EnSttFiles> {
    let files = sorted_files_in_dir(dir);
    let dir_is_whisper = dir
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().contains("whisper"));

    let mut prefixed_tokens: Option<(String, PathBuf)> = None;
    let mut plain_tokens: Option<PathBuf> = None;
    let mut has_whisper_onnx = false;

    for path in &files {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".onnx") && has_whisper_filename_hint(&lower) {
            has_whisper_onnx = true;
        }
        if lower == "tokens.txt" {
            plain_tokens = Some(path.clone());
        } else if lower.ends_with("-tokens.txt") {
            let prefix = lower.trim_end_matches("tokens.txt").to_string();
            let replace = prefixed_tokens
                .as_ref()
                .is_none_or(|(best_p, _)| !best_p.contains("en-") && prefix.contains("en-"));
            if replace {
                prefixed_tokens = Some((prefix, path.clone()));
            }
        }
    }

    let (prefix_hint, tokens) = if let Some((prefix, path)) = prefixed_tokens {
        (Some(prefix), path)
    } else if dir_is_whisper || has_whisper_onnx {
        (None, plain_tokens?)
    } else {
        return None;
    };

    // Guard against misclassifying a partial/complete transducer directory when no Whisper hint
    // exists on the tokens/model/dir names.
    if prefix_hint.is_none() && !dir_is_whisper && !has_whisper_onnx {
        return None;
    }

    let encoder = prefix_hint
        .as_deref()
        .and_then(|p| find_prefixed_role_onnx(&files, p, "encoder"))
        .or_else(|| find_role_onnx(&files, "encoder"))?;
    let decoder = prefix_hint
        .as_deref()
        .and_then(|p| find_prefixed_role_onnx(&files, p, "decoder"))
        .or_else(|| find_role_onnx(&files, "decoder"))?;

    Some(EnSttFiles {
        encoder,
        decoder,
        joiner: PathBuf::new(),
        tokens,
    })
}

fn find_en_transducer_in_dir(dir: &Path) -> Option<EnSttFiles> {
    let tokens = dir.join("tokens.txt");
    if !tokens.is_file() {
        return None;
    }
    let files = sorted_files_in_dir(dir);
    let encoder = find_role_onnx(&files, "encoder")?;
    let decoder = find_role_onnx(&files, "decoder")?;
    let joiner = find_role_onnx(&files, "joiner")?;
    Some(EnSttFiles {
        encoder,
        decoder,
        joiner,
        tokens,
    })
}

fn find_prefixed_role_onnx(files: &[PathBuf], prefix_lower: &str, role: &str) -> Option<PathBuf> {
    let filtered: Vec<PathBuf> = files
        .iter()
        .filter(|path| {
            path.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.to_ascii_lowercase().starts_with(prefix_lower))
        })
        .cloned()
        .collect();
    find_role_onnx(&filtered, role)
}

fn find_role_onnx(files: &[PathBuf], role: &str) -> Option<PathBuf> {
    let mut int8_named = None;
    let mut fallback = None;
    for path in files {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if !lower.contains(role) || !lower.ends_with(".onnx") {
            continue;
        }
        if lower.ends_with(".int8.onnx") {
            return Some(path.clone());
        }
        if lower.contains("int8") && int8_named.is_none() {
            int8_named = Some(path.clone());
        } else if fallback.is_none() {
            fallback = Some(path.clone());
        }
    }
    int8_named.or(fallback)
}

fn find_ta_stt_in_dir(dir: &Path) -> Option<TaSttFiles> {
    let tokens = dir.join("tokens.txt");
    if !tokens.is_file() {
        return None;
    }

    let exact_int8 = dir.join("model.int8.onnx");
    if exact_int8.is_file() {
        return Some(TaSttFiles {
            model: exact_int8,
            tokens,
        });
    }

    let files = sorted_files_in_dir(dir);
    let mut exact_fp32 = None;
    let mut any_int8 = None;
    let mut any_onnx = None;

    for path in files {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if !lower.ends_with(".onnx") {
            continue;
        }
        if lower == "model.onnx" && exact_fp32.is_none() {
            exact_fp32 = Some(path.clone());
        } else if (lower.ends_with(".int8.onnx") || lower.contains("int8")) && any_int8.is_none() {
            any_int8 = Some(path.clone());
        } else if any_onnx.is_none() {
            any_onnx = Some(path.clone());
        }
    }

    let model = any_int8.or(exact_fp32).or(any_onnx)?;
    Some(TaSttFiles { model, tokens })
}

fn path_to_c_safe_string(path: &Path) -> Result<String, AiError> {
    let s = path
        .to_str()
        .ok_or_else(|| AiError::ModelLoad(format!("non-UTF-8 model path: '{}'", path.display())))?;
    if CString::new(s).is_err() {
        return Err(AiError::ModelLoad(format!(
            "model path contains interior NUL byte: '{}'",
            path.display()
        )));
    }
    Ok(s.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn missing_stt_models_return_ok_none_without_panicking() {
        let dir = TempDir::new().expect("tempdir");
        let ai_cfg = AiConfig::default();

        assert!(discover_en_stt_files(dir.path()).is_none());
        assert!(discover_ta_stt_files(dir.path()).is_none());

        assert!(
            load_stt_for_language(dir.path(), Language::English, &ai_cfg)
                .expect("en missing")
                .is_none()
        );
        assert!(
            load_stt_for_language(dir.path(), Language::Tamil, &ai_cfg)
                .expect("ta missing")
                .is_none()
        );
    }

    #[test]
    fn discovers_en_int8_priority_and_nested_subdir() {
        let dir = TempDir::new().expect("tempdir");
        let nested = dir.path().join("stt_en/zipformer-en-20M");
        fs::create_dir_all(&nested).expect("mkdir");

        fs::write(nested.join("tokens.txt"), b"<blk> 0\n").expect("tokens");
        fs::write(nested.join("encoder-epoch-99.onnx"), b"fp32").expect("enc fp32");
        fs::write(nested.join("encoder-epoch-99.int8.onnx"), b"int8").expect("enc int8");
        fs::write(nested.join("decoder-epoch-99.onnx"), b"dec").expect("dec");
        fs::write(nested.join("joiner-epoch-99.int8.onnx"), b"join").expect("join");

        let found = discover_en_stt_files(dir.path()).expect("en files");
        assert_eq!(found.encoder, nested.join("encoder-epoch-99.int8.onnx"));
        assert_eq!(found.decoder, nested.join("decoder-epoch-99.onnx"));
        assert_eq!(found.joiner, nested.join("joiner-epoch-99.int8.onnx"));
        assert_eq!(found.tokens, nested.join("tokens.txt"));
    }

    #[test]
    fn discovers_ta_model_priority_and_errors_on_corrupt_onnx() {
        let dir = TempDir::new().expect("tempdir");
        let ta_dir = dir.path().join("stt_ta");
        fs::create_dir_all(&ta_dir).expect("mkdir");

        fs::write(ta_dir.join("tokens.txt"), b"<blk> 0\n").expect("tokens");
        fs::write(ta_dir.join("indicconformer-ta-ctc-int8.onnx"), b"int8").expect("ta int8");

        let found = discover_ta_stt_files(dir.path()).expect("ta files");
        assert_eq!(found.model, ta_dir.join("indicconformer-ta-ctc-int8.onnx"));
        assert_eq!(found.tokens, ta_dir.join("tokens.txt"));

        fs::write(ta_dir.join("model.int8.onnx"), b"corrupt").expect("model.int8");
        let found2 = discover_ta_stt_files(dir.path()).expect("ta files2");
        assert_eq!(found2.model, ta_dir.join("model.int8.onnx"));

        let err =
            load_stt_for_language(dir.path(), Language::Tamil, &AiConfig::default()).unwrap_err();
        assert!(matches!(err, AiError::ModelLoad(_)));
    }

    #[test]
    fn partial_en_and_corrupt_en_models_behave_cleanly() {
        let dir = TempDir::new().expect("tempdir");
        let en_dir = dir.path().join("stt_en");
        fs::create_dir_all(&en_dir).expect("mkdir");

        // Missing joiner -> Ok(None), no panic.
        fs::write(en_dir.join("tokens.txt"), b"<blk> 0\n").expect("tokens");
        fs::write(en_dir.join("encoder.int8.onnx"), b"enc").expect("enc");
        fs::write(en_dir.join("decoder.int8.onnx"), b"dec").expect("dec");
        assert!(discover_en_stt_files(dir.path()).is_none());
        assert!(
            load_stt_for_language(dir.path(), Language::English, &AiConfig::default())
                .expect("incomplete en")
                .is_none()
        );

        // Once joiner is present with corrupt ONNX bytes -> Err(AiError::ModelLoad).
        fs::write(en_dir.join("joiner.int8.onnx"), b"corrupt").expect("join");
        let err =
            load_stt_for_language(dir.path(), Language::English, &AiConfig::default()).unwrap_err();
        assert!(matches!(err, AiError::ModelLoad(_)));
    }

    #[test]
    fn offline_stt_pads_leading_and_trailing_silence_and_sanitizes_non_finite() {
        let input = [0.25_f32, f32::NAN, -0.5, f32::INFINITY];
        let padded = prepare_offline_stt_samples(&input);
        assert_eq!(OFFLINE_STT_LEADING_SILENCE_SAMPLES, 4_000);
        assert_eq!(OFFLINE_STT_TRAILING_SILENCE_SAMPLES, 8_000);
        assert_eq!(padded.len(), 4_000 + input.len() + 8_000);
        assert!(padded[..4_000].iter().all(|&s| s == 0.0));
        assert_eq!(padded[4_000], 0.25);
        assert_eq!(padded[4_001], 0.0);
        assert_eq!(padded[4_002], -0.5);
        assert_eq!(padded[4_003], 0.0);
        assert!(padded[4_004..].iter().all(|&s| s == 0.0));

        let en_padded = prepare_online_en_stt_samples(&input);
        assert_eq!(ONLINE_EN_STT_LEADING_SILENCE_SAMPLES, 14_400);
        assert_eq!(ONLINE_EN_STT_TRAILING_SILENCE_SAMPLES, 12_800);
        assert_eq!(en_padded.len(), 14_400 + input.len() + 12_800);
        assert!(en_padded[..14_400].iter().all(|&s| s == 0.0));
        assert_eq!(en_padded[14_400], 0.25);
        assert_eq!(en_padded[14_402], -0.5);
        assert!(en_padded[14_404..].iter().all(|&s| s == 0.0));
    }

    #[test]
    fn discovers_en_and_ta_stt_files_under_nested_stt_lang_layout() {
        let dir = TempDir::new().expect("tempdir");

        let en_nested = dir.path().join("stt/en/zipformer");
        fs::create_dir_all(&en_nested).expect("mkdir en");
        fs::write(en_nested.join("tokens.txt"), b"<blk> 0\n").expect("en tokens");
        fs::write(en_nested.join("encoder.int8.onnx"), b"enc").expect("en enc");
        fs::write(en_nested.join("decoder.int8.onnx"), b"dec").expect("en dec");
        fs::write(en_nested.join("joiner.int8.onnx"), b"join").expect("en join");

        let en_found = discover_en_stt_files(dir.path()).expect("en under stt/en");
        assert_eq!(en_found.encoder, en_nested.join("encoder.int8.onnx"));
        assert_eq!(en_found.decoder, en_nested.join("decoder.int8.onnx"));
        assert_eq!(en_found.joiner, en_nested.join("joiner.int8.onnx"));
        assert_eq!(en_found.tokens, en_nested.join("tokens.txt"));

        let ta_nested = dir.path().join("stt/ta/indicconformer");
        fs::create_dir_all(&ta_nested).expect("mkdir ta");
        fs::write(ta_nested.join("tokens.txt"), b"<blk> 0\n").expect("ta tokens");
        fs::write(ta_nested.join("model.int8.onnx"), b"ta").expect("ta model");

        let ta_found = discover_ta_stt_files(dir.path()).expect("ta under stt/ta");
        assert_eq!(ta_found.model, ta_nested.join("model.int8.onnx"));
        assert_eq!(ta_found.tokens, ta_nested.join("tokens.txt"));
    }

    #[test]
    fn discovers_whisper_int8_priority_over_fp32_and_legacy_zipformer() {
        let dir = TempDir::new().expect("tempdir");

        // Alphabetically earlier streaming-zipformer subdir must lose to Whisper subdir.
        let zip_dir = dir
            .path()
            .join("stt_en/sherpa-onnx-streaming-zipformer-en-20M");
        fs::create_dir_all(&zip_dir).expect("mkdir zip");
        fs::write(zip_dir.join("tokens.txt"), b"<blk> 0\n").expect("zip tokens");
        fs::write(zip_dir.join("encoder.int8.onnx"), b"zip-enc").expect("zip enc");
        fs::write(zip_dir.join("decoder.int8.onnx"), b"zip-dec").expect("zip dec");
        fs::write(zip_dir.join("joiner.int8.onnx"), b"zip-join").expect("zip join");

        let whisper_dir = dir.path().join("stt_en/sherpa-onnx-whisper-tiny.en");
        fs::create_dir_all(&whisper_dir).expect("mkdir whisper");
        fs::write(whisper_dir.join("tiny.en-tokens.txt"), b"a 0\n").expect("w tokens");
        fs::write(whisper_dir.join("tiny.en-encoder.onnx"), b"fp32-enc").expect("w enc fp32");
        fs::write(whisper_dir.join("tiny.en-encoder.int8.onnx"), b"int8-enc").expect("w enc int8");
        fs::write(whisper_dir.join("tiny.en-decoder.onnx"), b"fp32-dec").expect("w dec fp32");
        fs::write(whisper_dir.join("tiny.en-decoder.int8.onnx"), b"int8-dec").expect("w dec int8");

        let found = discover_en_stt_files(dir.path()).expect("whisper files");
        assert!(found.is_whisper());
        assert_eq!(found.encoder, whisper_dir.join("tiny.en-encoder.int8.onnx"));
        assert_eq!(found.decoder, whisper_dir.join("tiny.en-decoder.int8.onnx"));
        assert!(found.joiner.as_os_str().is_empty());
        assert_eq!(found.tokens, whisper_dir.join("tiny.en-tokens.txt"));
    }

    #[test]
    fn partial_and_corrupt_whisper_models_behave_cleanly() {
        let dir = TempDir::new().expect("tempdir");
        let whisper_dir = dir.path().join("stt/en/sherpa-onnx-whisper-tiny.en");
        fs::create_dir_all(&whisper_dir).expect("mkdir");

        // Missing decoder -> Ok(None), no panic.
        fs::write(whisper_dir.join("tiny.en-tokens.txt"), b"a 0\n").expect("tokens");
        fs::write(
            whisper_dir.join("tiny.en-encoder.int8.onnx"),
            b"corrupt-enc",
        )
        .expect("enc");
        assert!(discover_en_stt_files(dir.path()).is_none());
        assert!(
            load_stt_for_language(dir.path(), Language::English, &AiConfig::default())
                .expect("incomplete whisper")
                .is_none()
        );

        // Once corrupt decoder is present -> discovers Whisper and returns Err(AiError::ModelLoad).
        fs::write(
            whisper_dir.join("tiny.en-decoder.int8.onnx"),
            b"corrupt-dec",
        )
        .expect("dec");
        let found = discover_en_stt_files(dir.path()).expect("whisper discovered");
        assert!(found.is_whisper());

        let err =
            load_stt_for_language(dir.path(), Language::English, &AiConfig::default()).unwrap_err();
        assert!(matches!(err, AiError::ModelLoad(_)));
    }

    #[test]
    fn clean_whisper_transcript_strips_noise_markers_and_whitespace() {
        assert_eq!(clean_whisper_transcript("  [BLANK_AUDIO]  "), "");
        assert_eq!(
            clean_whisper_transcript(" (speaking in foreign language) "),
            ""
        );
        assert_eq!(clean_whisper_transcript(" [MUSIC] (silence) ... "), "");
        assert_eq!(
            clean_whisper_transcript("  Tell me a kural about friends. [BLANK_AUDIO]  "),
            "Tell me a kural about friends."
        );
        assert_eq!(
            clean_whisper_transcript(" <|startoftranscript|><|en|>  Kural 135  <|endoftext|> "),
            "Kural 135"
        );
        assert_eq!(
            clean_whisper_transcript(
                "   Tell me a cure all about friends Tell me a cure all about friends Tell  "
            ),
            "Tell me a cure all about friends"
        );
        assert_eq!(
            clean_whisper_transcript("Tell me about love Tell me about love Tell me about love"),
            "Tell me about love"
        );
    }

    #[test]
    fn whisper_end_to_end_transcribes_synthesized_english_commands_when_models_present() {
        let models_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let Some(en_files) = discover_en_stt_files(&models_dir) else {
            return;
        };
        if !en_files.is_whisper() {
            return;
        }

        let ai_cfg = AiConfig::default();
        let mut engine =
            crate::SpeechEngine::new(&models_dir, Language::English, &ai_cfg).expect("init speech");
        assert!(engine.stt_loaded(), "expected Whisper STT loaded");
        if !engine.tts_loaded() {
            return;
        }

        // Pure 1s silence should return empty after Whisper noise-marker stripping.
        let silence_out = engine
            .transcribe_timed(&vec![0.0_f32; 16_000], Language::English)
            .expect("silence transcribe");
        println!(
            "[whisper e2e] silence -> {:?} ({} ms)",
            silence_out.text, silence_out.latency_ms
        );
        assert!(
            silence_out.text.is_empty(),
            "expected empty transcript on pure silence, got {:?}",
            silence_out.text
        );

        let resample_to_16k = |pcm_i16: &[i16], src_rate_hz: u32| -> Vec<f32> {
            let lead = (src_rate_hz as usize) / 5; // 200 ms realistic mic pre-roll
            let mut f32_samples = Vec::with_capacity(lead + pcm_i16.len() + 960);
            f32_samples.resize(lead, 0.0);
            f32_samples.extend(pcm_i16.iter().map(|&s| f32::from(s) / 32768.0));
            // Flush trailing resampler window cleanly.
            f32_samples.resize(f32_samples.len() + 960, 0.0);
            let mut resampler =
                kural_audio::Resampler16k::new(src_rate_hz, 1).expect("resampler 16k");
            resampler
                .push_interleaved(&f32_samples)
                .expect("resample to 16k")
        };

        let cases: &[(&str, &[&str])] = &[
            ("friends", &["friend"]),
            ("tell me about love", &["love"]),
            ("kural 135", &["135", "thirty-five", "thirty five"]),
            ("tell me a kural about friends", &["friend"]),
            ("Thiruvalluvar AI English", &["english"]),
        ];

        for &(phrase, expected_any) in cases {
            let (tx, mut rx) = tokio::sync::mpsc::channel(16);
            let cancel = tokio_util::sync::CancellationToken::new();
            let drain = std::thread::spawn(move || while rx.blocking_recv().is_some() {});
            let (pcm_i16, sr_hz) = engine
                .synthesize_streaming_collecting(&[phrase], Language::English, 1.0, &cancel, &tx)
                .expect("tts synth")
                .expect("non-empty tts");
            drop(tx);
            let _ = drain.join();

            let samples_16k = resample_to_16k(&pcm_i16, sr_hz);
            let out = engine
                .transcribe_timed(&samples_16k, Language::English)
                .expect("whisper transcribe");
            println!(
                "[whisper e2e] input={phrase:?} -> transcript={:?} ({} ms)",
                out.text, out.latency_ms
            );
            let lower = out.text.to_ascii_lowercase();
            assert!(
                expected_any.iter().any(|needle| lower.contains(needle)),
                "Whisper transcript {:?} for {:?} did not contain any of {:?}",
                out.text,
                phrase,
                expected_any
            );
        }
    }
}
