use crate::AiError;
use kural_core::{AiConfig, Language, normalize_nfc_trimmed};
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use sherpa_onnx::{
    OfflineNemoEncDecCtcModelConfig, OfflineRecognizer, OfflineRecognizerConfig,
    OfflineWhisperModelConfig, OnlineRecognizer, OnlineRecognizerConfig,
    OnlineTransducerModelConfig,
};
use std::f32::consts::PI;
use std::ffi::CString;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

const STT_SAMPLE_RATE_HZ: i32 = 16_000;
const STT_FEATURE_DIM: i32 = 80;
/// Leading silence prepended to offline STT buffers (`300 ms` at `16 kHz`) so initial syllables
/// and soft opening consonants are never clipped.
pub(crate) const OFFLINE_STT_LEADING_SILENCE_SAMPLES: usize = 4_800;
/// Trailing silence appended to offline STT buffers (`400 ms` at `16 kHz`) so final syllables
/// and stop-consonant releases flush cleanly.
pub(crate) const OFFLINE_STT_TRAILING_SILENCE_SAMPLES: usize = 6_400;
/// Leading/trailing context kept when trimming dead silence around active speech frames.
const STT_TRIM_LEAD_KEEP_SAMPLES: usize = 3_200; // 200 ms @ 16 kHz
const STT_TRIM_TRAIL_KEEP_SAMPLES: usize = 4_000; // 250 ms @ 16 kHz
const STT_FRAME_SAMPLES: usize = 320; // 20 ms @ 16 kHz
/// Gentle 1-pole high-pass cutoff (`80 Hz`) to remove DC drift and AC/fan rumble without touching
/// speech fundamentals or consonants.
const STT_HPF_CUTOFF_HZ: f32 = 80.0;
/// STFT parameters for ultra-gentle pure-Rust stationary noise attenuation (`32 ms` window, `50%`
/// overlap). Applied only at genuinely low SNR (`<= 12 dB`) with at most `-6 dB` attenuation.
const STFT_FFT_SIZE: usize = 512;
const STFT_HOP_SIZE: usize = 256;
const STFT_SUBTRACTION_ALPHA: f32 = 0.30;
const STFT_SPECTRAL_FLOOR: f32 = 0.50;
const STFT_HIGH_SNR_SKIP_DB: f32 = 12.0;
/// Pre-STT bounded AGC parameters (max `+10 dB` = `3.16×` gain).
const STT_AGC_TARGET_RMS: f32 = 0.10;
const STT_AGC_TARGET_PEAK: f32 = 0.85;
const STT_AGC_MAX_GAIN: f32 = 3.16;
const STT_AGC_MIN_ACTIVE_RMS: f32 = 0.002;
const STT_SOFT_LIMIT_KNEE: f32 = 0.85;
const STT_HARD_CLAMP_CEILING: f32 = 0.98;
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

fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    if rms.is_finite() { rms } else { 0.0 }
}

fn estimate_frame_noise_and_speech_rms(samples: &[f32]) -> (f32, f32, Vec<f32>) {
    let mut frame_rms = Vec::with_capacity(samples.len().div_ceil(STT_FRAME_SAMPLES));
    for chunk in samples.chunks(STT_FRAME_SAMPLES) {
        frame_rms.push(compute_rms(chunk));
    }
    if frame_rms.is_empty() {
        return (0.0, 0.0, frame_rms);
    }
    let mut sorted = frame_rms.clone();
    sorted.sort_by(f32::total_cmp);
    let q20_idx = ((sorted.len() - 1) * 20) / 100;
    let q90_idx = ((sorted.len() - 1) * 90) / 100;
    (sorted[q20_idx], sorted[q90_idx], frame_rms)
}

/// Lightweight pure-Rust 1-pole high-pass filter (`80 Hz` at `16 kHz`) that removes DC drift
/// and low-frequency AC/fan rumble without distorting speech fundamentals or consonants.
pub(crate) fn apply_high_pass_80hz(samples: &mut [f32]) {
    if samples.len() < 2 {
        return;
    }
    let alpha = 1.0_f32 / (1.0_f32 + (2.0 * PI * STT_HPF_CUTOFF_HZ) / STT_SAMPLE_RATE_HZ as f32);
    let mut prev_x = samples[0];
    let mut prev_y = 0.0_f32;
    samples[0] = 0.0;
    for s in samples.iter_mut().skip(1) {
        let x = if s.is_finite() { *s } else { 0.0 };
        let y = alpha * (prev_y + x - prev_x);
        prev_x = x;
        prev_y = if y.is_finite() { y } else { 0.0 };
        *s = prev_y;
    }
}

/// Ultra-gentle pure-Rust STFT stationary noise attenuation (`512`-point periodic Hann window,
/// `50%` overlap) using `rustfft`.
///
/// Estimates the stationary noise magnitude spectrum from the quietest `20%` of frames and
/// subtracts `0.30 * noise_mag` with a `0.50 * mag` floor (max `-6 dB` attenuation, avoiding
/// spectral holes and preserving consonants for ASR). Skips buffers shorter than `512` samples,
/// near-silence, or normal/moderate-SNR utterances (`SNR > 12 dB`).
pub(crate) fn suppress_stationary_noise(samples: &mut [f32]) {
    if samples.len() < STFT_FFT_SIZE {
        return;
    }

    let (noise_rms, speech_rms, _) = estimate_frame_noise_and_speech_rms(samples);
    if noise_rms < 1e-4 || speech_rms < STT_AGC_MIN_ACTIVE_RMS {
        return;
    }
    let snr_db = 20.0 * (speech_rms / noise_rms.max(1e-6)).log10();
    if snr_db.is_finite() && snr_db > STFT_HIGH_SNR_SKIP_DB {
        return;
    }

    let window: Vec<f32> = (0..STFT_FFT_SIZE)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / STFT_FFT_SIZE as f32).cos()))
        .collect();

    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(STFT_FFT_SIZE);
    let fft_inv = planner.plan_fft_inverse(STFT_FFT_SIZE);

    let mut frame_starts = Vec::with_capacity(samples.len().div_ceil(STFT_HOP_SIZE));
    let mut pos = 0usize;
    while pos < samples.len() {
        frame_starts.push(pos);
        if pos + STFT_FFT_SIZE >= samples.len() && pos > 0 {
            break;
        }
        pos += STFT_HOP_SIZE;
    }
    if frame_starts.is_empty() {
        return;
    }

    let mut spectra: Vec<Vec<Complex<f32>>> = Vec::with_capacity(frame_starts.len());
    let mut energies: Vec<(f32, usize)> = Vec::with_capacity(frame_starts.len());

    for (idx, &start) in frame_starts.iter().enumerate() {
        let mut buf = vec![Complex::new(0.0_f32, 0.0_f32); STFT_FFT_SIZE];
        let mut energy = 0.0_f32;
        for (i, &w) in window.iter().enumerate() {
            let s = samples.get(start + i).copied().unwrap_or(0.0);
            let windowed = if s.is_finite() { s * w } else { 0.0 };
            buf[i].re = windowed;
            energy += windowed * windowed;
        }
        fft_fwd.process(&mut buf);
        spectra.push(buf);
        energies.push((energy, idx));
    }

    // Estimate stationary noise magnitude spectrum from the quietest 20% of frames.
    energies.sort_by(|a, b| a.0.total_cmp(&b.0));
    let noise_frame_count = ((energies.len() * 20) / 100).max(1);
    let mut noise_mag = vec![0.0_f32; STFT_FFT_SIZE];
    for &(_, frame_idx) in &energies[..noise_frame_count] {
        for (bin, c) in spectra[frame_idx].iter().enumerate() {
            noise_mag[bin] += c.norm();
        }
    }
    let inv_noise_count = 1.0 / noise_frame_count as f32;
    for m in &mut noise_mag {
        *m *= inv_noise_count;
    }

    // Spectral subtraction with 0.15 floor + weighted overlap-add reconstruction.
    let mut out = vec![0.0_f32; samples.len()];
    let mut norm = vec![0.0_f32; samples.len()];
    let inv_fft_len = 1.0 / STFT_FFT_SIZE as f32;

    for (start, spec) in frame_starts.into_iter().zip(spectra.iter_mut()) {
        for (bin, c) in spec.iter_mut().enumerate() {
            let mag = c.norm();
            if mag > 1e-12 {
                let subtracted = mag - STFT_SUBTRACTION_ALPHA * noise_mag[bin];
                let target_mag = subtracted.max(STFT_SPECTRAL_FLOOR * mag);
                *c *= target_mag / mag;
            }
        }
        fft_inv.process(spec);

        let copy_len = STFT_FFT_SIZE.min(samples.len().saturating_sub(start));
        for i in 0..copy_len {
            let w = window[i];
            out[start + i] += spec[i].re * inv_fft_len * w;
            norm[start + i] += w * w;
        }
    }

    for (i, dst) in samples.iter_mut().enumerate() {
        if norm[i] > 1e-4 {
            let v = out[i] / norm[i];
            *dst = if v.is_finite() { v } else { 0.0 };
        }
    }
}

fn trim_dead_silence_slice(samples: &[f32]) -> &[f32] {
    let (noise_rms, _speech_rms, frame_rms) = estimate_frame_noise_and_speech_rms(samples);
    if frame_rms.len() < 3 {
        return samples;
    }
    let peak_frame_rms = frame_rms.iter().copied().fold(0.0_f32, f32::max);
    let gate = (noise_rms * 2.4).max(0.004);
    if peak_frame_rms <= (noise_rms * 2.6).max(0.004) {
        return samples;
    }

    // Require 2 consecutive active frames (40 ms) to reject isolated noise spikes in moderate
    // room noise (+10 dB SNR). Fall back to a single frame only for clear high-SNR impulses.
    let pair_first = frame_rms
        .windows(2)
        .position(|w| w[0] >= gate && w[1] >= gate);
    let pair_last = frame_rms
        .windows(2)
        .rposition(|w| w[0] >= gate && w[1] >= gate)
        .map(|idx| idx + 1);
    let (first_active, last_active) = match (pair_first, pair_last) {
        (Some(f), Some(l)) => (f, l),
        _ => {
            if peak_frame_rms < (noise_rms * 4.0).max(0.008) {
                return samples;
            }
            let Some(f) = frame_rms.iter().position(|&r| r >= gate) else {
                return samples;
            };
            let Some(l) = frame_rms.iter().rposition(|&r| r >= gate) else {
                return samples;
            };
            (f, l)
        }
    };

    let start = (first_active * STT_FRAME_SAMPLES).saturating_sub(STT_TRIM_LEAD_KEEP_SAMPLES);
    let end =
        ((last_active + 1) * STT_FRAME_SAMPLES + STT_TRIM_TRAIL_KEEP_SAMPLES).min(samples.len());
    if start < end {
        &samples[start..end]
    } else {
        samples
    }
}

fn apply_bounded_stt_agc(samples: &mut [f32]) {
    let (noise_rms, _speech_rms, frame_rms) = estimate_frame_noise_and_speech_rms(samples);
    if frame_rms.is_empty() {
        return;
    }
    let active_cutoff = (noise_rms * 1.5).max(STT_AGC_MIN_ACTIVE_RMS);
    let mut active_sum_sq = 0.0_f64;
    let mut active_count = 0usize;
    for (chunk, &r) in samples.chunks(STT_FRAME_SAMPLES).zip(frame_rms.iter()) {
        if r >= active_cutoff {
            for &s in chunk {
                let v = f64::from(s);
                active_sum_sq += v * v;
            }
            active_count += chunk.len();
        }
    }

    // Never amplify pure silence or stationary low-level noise with no active speech frames.
    if active_count == 0 {
        return;
    }
    let active_rms = (active_sum_sq / active_count as f64).sqrt() as f32;

    let gain = if active_rms >= STT_AGC_MIN_ACTIVE_RMS {
        let max_peak = samples.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        let rms_gain = (STT_AGC_TARGET_RMS / active_rms).min(STT_AGC_MAX_GAIN);
        let peak_gain = if max_peak > 1e-6 {
            STT_AGC_TARGET_PEAK / max_peak
        } else {
            1.0
        };
        rms_gain.min(peak_gain).max(0.1)
    } else {
        1.0
    };

    let headroom = STT_HARD_CLAMP_CEILING - STT_SOFT_LIMIT_KNEE;
    for s in samples.iter_mut() {
        let scaled = *s * gain;
        let abs = scaled.abs();
        let limited = if abs <= STT_SOFT_LIMIT_KNEE {
            scaled
        } else {
            let excess = (abs - STT_SOFT_LIMIT_KNEE) / headroom;
            scaled.signum() * (STT_SOFT_LIMIT_KNEE + headroom * excess.tanh())
        };
        *s = if limited.is_finite() {
            limited.clamp(-STT_HARD_CLAMP_CEILING, STT_HARD_CLAMP_CEILING)
        } else {
            0.0
        };
    }
}

fn pad_and_sanitize_stt_samples(
    samples_16k: &[f32],
    leading_silence: usize,
    trailing_silence: usize,
) -> Vec<f32> {
    let mut sanitized: Vec<f32> = samples_16k
        .iter()
        .map(|&s| if s.is_finite() { s } else { 0.0 })
        .collect();

    let active_slice = if sanitized.len() >= STFT_FFT_SIZE {
        // 1. DC offset removal + gentle 80 Hz high-pass filter (kills DC & AC/fan rumble).
        let mean = sanitized.iter().map(|&s| f64::from(s)).sum::<f64>() / sanitized.len() as f64;
        if mean.is_finite() {
            let dc = mean as f32;
            for s in &mut sanitized {
                *s -= dc;
            }
        }
        apply_high_pass_80hz(&mut sanitized);
        // 2. Ultra-gentle stationary STFT attenuation (only when SNR <= 12 dB, max -6 dB).
        suppress_stationary_noise(&mut sanitized);
        // 3. Trim leading/trailing dead silence while preserving 200 ms lead / 250 ms trail context.
        let mut trimmed = trim_dead_silence_slice(&sanitized).to_vec();
        // 4. Bounded active-RMS AGC (max +10 dB, peak <= 0.85) + soft-knee safety limiter.
        apply_bounded_stt_agc(&mut trimmed);
        trimmed
    } else {
        sanitized
    };

    let total_len = leading_silence + active_slice.len() + trailing_silence;
    let mut padded = Vec::with_capacity(total_len);
    padded.resize(leading_silence, 0.0);
    padded.extend_from_slice(&active_slice);
    padded.resize(total_len, 0.0);
    padded
}

/// Condition (DC removal, 80 Hz HPF, gentle low-SNR STFT attenuation, silence trim, bounded AGC),
/// sanitize non-finite samples, and pad with `300 ms` leading (`4_800` samples) and `400 ms`
/// trailing (`6_400` samples) zero-silence for offline STT decoding (Whisper EN and NeMo CTC TA).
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
        assert_eq!(OFFLINE_STT_LEADING_SILENCE_SAMPLES, 4_800);
        assert_eq!(OFFLINE_STT_TRAILING_SILENCE_SAMPLES, 6_400);
        assert_eq!(padded.len(), 4_800 + input.len() + 6_400);
        assert!(padded[..4_800].iter().all(|&s| s == 0.0));
        assert_eq!(padded[4_800], 0.25);
        assert_eq!(padded[4_801], 0.0);
        assert_eq!(padded[4_802], -0.5);
        assert_eq!(padded[4_803], 0.0);
        assert!(padded[4_804..].iter().all(|&s| s == 0.0));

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
    fn gentle_stt_conditioning_removes_rumble_trims_noise_and_caps_agc() {
        // Deterministic pseudo-random white noise generator (no external crate).
        let mut seed: u32 = 0x1234_5678;
        let mut next_white = || -> f32 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 9) as f32 / ((1_u32 << 23) as f32)) * 2.0 - 1.0
        };

        // 1. 80 Hz HPF strongly attenuates 30 Hz rumble while preserving 440 Hz speech tone.
        let mut rumble: Vec<f32> = (0..16_000)
            .map(|i| 0.2 * (2.0 * PI * 30.0 * i as f32 / 16_000.0).sin())
            .collect();
        let rumble_before = compute_rms(&rumble[4_000..]);
        apply_high_pass_80hz(&mut rumble);
        let rumble_after = compute_rms(&rumble[4_000..]);
        assert!(
            rumble_after < rumble_before * 0.45,
            "expected 80 Hz HPF to attenuate 30 Hz rumble, before={rumble_before:.4}, after={rumble_after:.4}"
        );

        let mut voice_tone: Vec<f32> = (0..16_000)
            .map(|i| 0.2 * (2.0 * PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        let tone_before = compute_rms(&voice_tone[4_000..]);
        apply_high_pass_80hz(&mut voice_tone);
        let tone_after = compute_rms(&voice_tone[4_000..]);
        assert!(
            tone_after > tone_before * 0.90,
            "expected 80 Hz HPF to preserve 440 Hz speech tone, before={tone_before:.4}, after={tone_after:.4}"
        );

        // 2. Low-SNR (+10 dB) clip: gentle STFT improves SNR slightly without exceeding -6 dB attenuation.
        let total = 32_000_usize;
        let mut noisy_10db = Vec::with_capacity(total);
        for i in 0..total {
            let t = i as f32 / 16_000.0;
            let hiss = 0.025 * next_white(); // RMS ~0.0144
            let speech = if (12_000..20_000).contains(&i) {
                0.065 * (2.0 * PI * 440.0 * t).sin() // RMS ~0.046 -> ~+10 dB SNR
            } else {
                0.0
            };
            noisy_10db.push(hiss + speech);
        }
        let noise_before = compute_rms(&noisy_10db[1_000..9_000]);
        let speech_before = compute_rms(&noisy_10db[13_000..19_000]);
        let snr_before = 20.0 * (speech_before / noise_before.max(1e-7)).log10();

        let mut denoised = noisy_10db.clone();
        suppress_stationary_noise(&mut denoised);
        let noise_after = compute_rms(&denoised[1_000..9_000]);
        let speech_after = compute_rms(&denoised[13_000..19_000]);
        let snr_after = 20.0 * (speech_after / noise_after.max(1e-7)).log10();
        assert!(
            snr_after > snr_before,
            "expected gentle low-SNR STFT to preserve/improve SNR, before={snr_before:.1} dB, after={snr_after:.1} dB"
        );
        assert!(
            speech_after >= speech_before * 0.85,
            "expected speech preserved without aggressive attenuation, before={speech_before:.4}, after={speech_after:.4}"
        );

        // 3. Moderate/high SNR (> 12 dB) skips STFT completely (bit-exact passthrough).
        let mut clean_18db = Vec::with_capacity(total);
        for i in 0..total {
            let t = i as f32 / 16_000.0;
            let hiss = 0.008 * next_white();
            let speech = if (12_000..20_000).contains(&i) {
                0.08 * (2.0 * PI * 440.0 * t).sin()
            } else {
                0.0
            };
            clean_18db.push(hiss + speech);
        }
        let mut clean_copy = clean_18db.clone();
        suppress_stationary_noise(&mut clean_copy);
        assert_eq!(
            clean_copy, clean_18db,
            "SNR > 12 dB must skip STFT entirely"
        );

        // 4. Trimming handles +10 dB SNR leading/trailing noise and full pipeline stays bounded.
        let prepared = prepare_offline_stt_samples(&noisy_10db);
        assert!(
            prepared.len()
                < noisy_10db.len()
                    + OFFLINE_STT_LEADING_SILENCE_SAMPLES
                    + OFFLINE_STT_TRAILING_SILENCE_SAMPLES,
            "expected excess +10 dB leading/trailing noise trimmed: prepared={} raw+pad={}",
            prepared.len(),
            noisy_10db.len()
                + OFFLINE_STT_LEADING_SILENCE_SAMPLES
                + OFFLINE_STT_TRAILING_SILENCE_SAMPLES
        );
        assert!(
            prepared
                .iter()
                .all(|s| s.is_finite() && s.abs() <= STT_HARD_CLAMP_CEILING)
        );

        // 5. AGC caps boost at +10 dB (3.16x) and leaves pure silence strictly zero.
        let mut quiet: Vec<f32> = (0..16_000)
            .map(|i| 0.008 * (2.0 * PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        let quiet_peak_before = quiet.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        apply_bounded_stt_agc(&mut quiet);
        let quiet_peak_after = quiet.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        assert!(
            quiet_peak_after <= quiet_peak_before * (STT_AGC_MAX_GAIN + 0.02),
            "expected AGC gain capped at {STT_AGC_MAX_GAIN}x, got {:.2}x",
            quiet_peak_after / quiet_peak_before
        );

        let silence = vec![0.0_f32; 8_000];
        let prepared_silence = prepare_offline_stt_samples(&silence);
        assert!(prepared_silence.iter().all(|&s| s == 0.0));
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
