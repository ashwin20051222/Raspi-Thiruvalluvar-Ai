//! Real-microphone / WAV calibration helper for the Voice Age AI (`--calibrate-age`).
//!
//! Runs the exact production [`AgeClassifier`] on live microphone captures (same
//! `VadCommand` capture path + Silero VAD as the Start screen) or on pre-recorded `16 kHz` mono
//! WAV files and prints one row per utterance with every acoustic metric the classifier uses:
//! `f0_median`, `f0_iqr`, `F1/F2/F3`, `vtl_cm`, `snr_db`, per-tier probabilities and margin.
//!
//! Each utterance is classified twice:
//! * with the *strict* production gates (`[age_ai]` from `config.toml`) to show what the app
//!   would do (`accepted`, `low_confidence`, or a `retry:*` rejection), and
//! * with a *permissive* copy of the same config (gates disabled, offsets kept) so the raw
//!   acoustic metrics are still visible when a capture is rejected by a quality gate.
//!
//! Only numeric metrics are printed or written to JSON; **no audio is stored**.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};
use std::time::Duration;

use kural_audio::{AudioHandle, CapturedAudio, VadBackend};
use kural_core::{AgeAiConfig, AgeGroup, AgeOutcome, AppConfig, CaptureMode, RetryReason};
use serde::Serialize;

use crate::{AgeClassifier, SherpaSileroVad, parse_wav_pcm_mono_i16};

const DEFAULT_UTTERANCES: usize = 8;
const MAX_UTTERANCES: usize = 50;
const PAUSE_BETWEEN_CAPTURES: Duration = Duration::from_millis(1200);
const WAV_FRAME_SAMPLES: usize = 480; // 30 ms @ 16 kHz

/// Parsed `--calibrate-age` options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalibrationOptions {
    /// Number of live microphone utterances to capture (ignored when `wav_files` is non-empty).
    pub count: usize,
    /// Optional ground-truth tier for every utterance (enables accuracy reporting).
    pub expect: Option<AgeGroup>,
    /// Analyse these `16 kHz` mono WAV files instead of using the microphone.
    pub wav_files: Vec<PathBuf>,
    /// Optional path to write the full metrics report as JSON.
    pub json_out: Option<PathBuf>,
    /// Override the per-utterance maximum capture length in seconds.
    pub max_secs: Option<u32>,
}

impl Default for CalibrationOptions {
    fn default() -> Self {
        Self {
            count: DEFAULT_UTTERANCES,
            expect: None,
            wav_files: Vec::new(),
            json_out: None,
            max_secs: None,
        }
    }
}

/// Usage text for the calibration options.
pub const CALIBRATION_USAGE: &str = "\
Age calibration options:
  --count N          Number of live mic utterances to record (default 8, max 50)
  --expect TIER      Ground-truth tier for all utterances: kids | youth | adult
  --wav PATH         Analyse a 16 kHz mono WAV instead of the mic (repeatable)
  --json PATH        Also write the metrics report to PATH as JSON (no audio is stored)
  --max-secs N       Maximum seconds per live utterance (default [audio].max_command_duration_ms)";

/// Parse a tier name (`kids`, `youth`, `teen`, `adult`) into an [`AgeGroup`].
#[must_use]
pub fn parse_tier(raw: &str) -> Option<AgeGroup> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "kids" | "kid" | "child" | "children" => Some(AgeGroup::Kids),
        "youth" | "teen" | "teens" | "teenager" => Some(AgeGroup::Youth),
        "adult" | "adults" => Some(AgeGroup::Adult),
        _ => None,
    }
}

/// Parse the arguments that follow `--calibrate-age` / `calibrate-age`.
pub fn parse_calibration_args<I, S>(args: I) -> Result<CalibrationOptions, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut opts = CalibrationOptions::default();
    let mut it = args.into_iter();
    while let Some(raw) = it.next() {
        match raw.as_ref() {
            "--count" => {
                let v = it.next().ok_or("missing value after --count")?;
                let n: usize = v
                    .as_ref()
                    .parse()
                    .map_err(|_| format!("invalid --count: {}", v.as_ref()))?;
                if !(1..=MAX_UTTERANCES).contains(&n) {
                    return Err(format!("--count must be between 1 and {MAX_UTTERANCES}"));
                }
                opts.count = n;
            }
            "--expect" => {
                let v = it.next().ok_or("missing value after --expect")?;
                opts.expect = Some(parse_tier(v.as_ref()).ok_or_else(|| {
                    format!(
                        "invalid --expect '{}': use kids | youth | adult",
                        v.as_ref()
                    )
                })?);
            }
            "--wav" => {
                let v = it.next().ok_or("missing path after --wav")?;
                opts.wav_files.push(PathBuf::from(v.as_ref()));
            }
            "--json" => {
                let v = it.next().ok_or("missing path after --json")?;
                opts.json_out = Some(PathBuf::from(v.as_ref()));
            }
            "--max-secs" => {
                let v = it.next().ok_or("missing value after --max-secs")?;
                let n: u32 = v
                    .as_ref()
                    .parse()
                    .map_err(|_| format!("invalid --max-secs: {}", v.as_ref()))?;
                if !(1..=60).contains(&n) {
                    return Err("--max-secs must be between 1 and 60".to_string());
                }
                opts.max_secs = Some(n);
            }
            other => return Err(format!("unknown calibration argument: {other}")),
        }
    }
    Ok(opts)
}

/// Acoustic metrics extracted for one utterance.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CalibrationFeatures {
    pub f0_median: f32,
    pub f0_iqr: f32,
    pub f1_hz: f32,
    pub f2_hz: f32,
    pub f3_hz: f32,
    pub vtl_cm: f32,
    pub formant_dispersion_hz: f32,
    pub formant_frames_used: usize,
    pub spectral_centroid_hz: f32,
    pub spectral_tilt_db: f32,
    pub hnr_db: f32,
}

/// One calibration utterance.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CalibrationRow {
    pub index: usize,
    pub source: String,
    pub expected: Option<AgeGroup>,
    pub voiced_ms: u32,
    pub snr_db: f32,
    pub rms_level: f32,
    pub clipping_ratio: f32,
    /// Production gate verdict: `accepted`, `low_confidence`, or `retry:<reason>`.
    pub gate: String,
    pub features: Option<CalibrationFeatures>,
    /// Probabilities `[Kids, Youth, Adult]` (zeros when no features could be extracted).
    pub probs: [f32; 3],
    pub confidence: f32,
    pub margin: f32,
    /// Raw argmax tier from the permissive pass (ignores confidence/margin gates).
    pub predicted: Option<AgeGroup>,
    /// Tier the app would route to without asking the user (`None` for low confidence/retry).
    pub routed: Option<AgeGroup>,
}

fn retry_label(reason: RetryReason) -> &'static str {
    match reason {
        RetryReason::TooQuiet => "too_quiet",
        RetryReason::TooShort => "too_short",
        RetryReason::TooNoisy => "too_noisy",
        RetryReason::Clipped => "clipped",
        RetryReason::HardwareUnavailable => "hardware_unavailable",
    }
}

fn tier_idx(age: AgeGroup) -> usize {
    match age {
        AgeGroup::Kids => 0,
        AgeGroup::Youth => 1,
        AgeGroup::Adult => 2,
    }
}

fn tier_short(age: Option<AgeGroup>) -> &'static str {
    match age {
        Some(AgeGroup::Kids) => "Kids",
        Some(AgeGroup::Youth) => "Youth",
        Some(AgeGroup::Adult) => "Adult",
        None => "-",
    }
}

/// Copy of `cfg` with every quality gate disabled while keeping calibration offsets.
#[must_use]
pub fn permissive_config(cfg: &AgeAiConfig) -> AgeAiConfig {
    AgeAiConfig {
        min_voiced_ms: 0,
        min_snr_db: f32::NEG_INFINITY,
        max_clipping_ratio: f32::INFINITY,
        min_rms_level: 0.0,
        ..cfg.clone()
    }
}

/// Classify one capture with strict and permissive gates and flatten it into a [`CalibrationRow`].
#[must_use]
pub fn analyze_capture(
    strict: &AgeClassifier,
    permissive: &AgeClassifier,
    audio: &CapturedAudio,
    index: usize,
    source: String,
    expected: Option<AgeGroup>,
) -> CalibrationRow {
    let strict_report = strict.classify_with_diagnostics(audio);
    let (gate, routed) = match &strict_report.outcome {
        AgeOutcome::Retry(reason) => (format!("retry:{}", retry_label(*reason)), None),
        AgeOutcome::Detected(det) if det.low_confidence => ("low_confidence".to_string(), None),
        AgeOutcome::Detected(det) => ("accepted".to_string(), Some(det.age)),
    };

    let report = if strict_report.features.is_some() {
        strict_report
    } else {
        permissive.classify_with_diagnostics(audio)
    };

    let (predicted, confidence) = match &report.outcome {
        AgeOutcome::Detected(det) => (Some(det.age), det.confidence),
        AgeOutcome::Retry(_) => (None, 0.0),
    };
    let features = report.features.as_ref().map(|f| CalibrationFeatures {
        f0_median: f.f0_median,
        f0_iqr: f.f0_iqr,
        f1_hz: f.f1_hz,
        f2_hz: f.f2_hz,
        f3_hz: f.f3_hz,
        vtl_cm: f.vtl_cm,
        formant_dispersion_hz: f.formant_dispersion_hz,
        formant_frames_used: f.formant_frames_used,
        spectral_centroid_hz: f.spectral_centroid_hz,
        spectral_tilt_db: f.spectral_tilt_db,
        hnr_db: f.hnr_db,
    });

    CalibrationRow {
        index,
        source,
        expected,
        voiced_ms: audio.voiced_ms,
        snr_db: audio.snr_db,
        rms_level: audio.rms_level,
        clipping_ratio: audio.clipping_ratio,
        gate,
        features,
        probs: report.class_probs,
        confidence,
        margin: report.confidence_margin,
        predicted,
        routed,
    }
}

fn frame_rms(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    (frame.iter().map(|&s| s * s).sum::<f32>() / frame.len() as f32).sqrt()
}

/// Approximate the live capture pipeline for an offline `16 kHz` recording: a `30 ms` energy
/// VAD derives `voiced_ms`, `snr_db`, `speech_only_16k`, and `pre_roll_noise_16k`.
#[must_use]
pub fn captured_audio_from_samples(samples_16k: &[f32]) -> CapturedAudio {
    let rms_all: Vec<f32> = samples_16k
        .chunks_exact(WAV_FRAME_SAMPLES)
        .map(frame_rms)
        .collect();
    if rms_all.is_empty() {
        return CapturedAudio {
            samples_16k: samples_16k.to_vec(),
            speech_only_16k: Vec::new(),
            pre_roll_noise_16k: Vec::new(),
            voiced_ms: 0,
            snr_db: 0.0,
            clipping_ratio: 0.0,
            rms_level: frame_rms(samples_16k),
        };
    }

    let mut sorted = rms_all.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let noise_floor = sorted[sorted.len() / 10].max(1e-5);
    let threshold = (noise_floor * 3.0).max(0.01);

    let voiced: Vec<usize> = rms_all
        .iter()
        .enumerate()
        .filter(|&(_, &r)| r >= threshold)
        .map(|(i, _)| i)
        .collect();

    let clipped = samples_16k.iter().filter(|s| s.abs() >= 0.99).count();
    let clipping_ratio = clipped as f32 / samples_16k.len().max(1) as f32;

    let (Some(&first), Some(&last)) = (voiced.first(), voiced.last()) else {
        return CapturedAudio {
            samples_16k: samples_16k.to_vec(),
            speech_only_16k: Vec::new(),
            pre_roll_noise_16k: Vec::new(),
            voiced_ms: 0,
            snr_db: 0.0,
            clipping_ratio,
            rms_level: frame_rms(samples_16k),
        };
    };

    let speech_only =
        samples_16k[first * WAV_FRAME_SAMPLES..(last + 1) * WAV_FRAME_SAMPLES].to_vec();
    let pre_roll_len = (first * WAV_FRAME_SAMPLES).min(3200);
    let pre_roll =
        samples_16k[first * WAV_FRAME_SAMPLES - pre_roll_len..first * WAV_FRAME_SAMPLES].to_vec();
    let mean_voiced = voiced.iter().map(|&i| rms_all[i]).sum::<f32>() / voiced.len() as f32;
    let snr_db = 20.0 * (mean_voiced / noise_floor).log10();

    CapturedAudio {
        rms_level: frame_rms(&speech_only),
        samples_16k: samples_16k.to_vec(),
        speech_only_16k: speech_only,
        pre_roll_noise_16k: pre_roll,
        voiced_ms: (voiced.len() * 30) as u32,
        snr_db,
        clipping_ratio,
    }
}

/// Aggregate statistics and actionable tuning hints over a calibration run.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CalibrationSummary {
    pub total: usize,
    pub with_features: usize,
    pub routed: usize,
    pub low_confidence: usize,
    pub gate_failures: BTreeMap<String, usize>,
    /// Predicted-tier counts `[Kids, Youth, Adult]` (permissive pass).
    pub predicted_counts: [usize; 3],
    pub modal_tier: Option<AgeGroup>,
    /// Fraction of rows with features whose predicted tier equals the modal tier.
    pub stability: Option<f32>,
    pub expected: Option<AgeGroup>,
    pub expected_accuracy: Option<f32>,
    pub f0_median_hz: Option<f32>,
    pub f0_min_hz: Option<f32>,
    pub f0_max_hz: Option<f32>,
    pub vtl_median_cm: Option<f32>,
    pub margin_median: Option<f32>,
    pub voiced_ms_median: Option<u32>,
    pub advice: Vec<String>,
}

fn median_f32(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    Some(if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) / 2.0
    })
}

/// Summarise `rows` against the production gate settings in `cfg`.
#[must_use]
pub fn summarize(
    rows: &[CalibrationRow],
    cfg: &AgeAiConfig,
    expected: Option<AgeGroup>,
) -> CalibrationSummary {
    let total = rows.len();
    let mut gate_failures: BTreeMap<String, usize> = BTreeMap::new();
    let mut predicted_counts = [0_usize; 3];
    let mut f0s = Vec::new();
    let mut vtls = Vec::new();
    let mut margins = Vec::new();
    let mut voiced = Vec::new();
    let mut routed = 0;
    let mut low_confidence = 0;
    let mut with_features = 0;

    for row in rows {
        voiced.push(row.voiced_ms as f32);
        if row.routed.is_some() {
            routed += 1;
        }
        if row.gate == "low_confidence" {
            low_confidence += 1;
        }
        if row.gate.starts_with("retry:") {
            *gate_failures.entry(row.gate.clone()).or_insert(0) += 1;
        }
        if let Some(f) = &row.features {
            with_features += 1;
            f0s.push(f.f0_median);
            vtls.push(f.vtl_cm);
            margins.push(row.margin);
        }
        if let Some(p) = row.predicted {
            predicted_counts[tier_idx(p)] += 1;
        }
    }

    let predicted_total: usize = predicted_counts.iter().sum();
    let modal_tier = if predicted_total == 0 {
        None
    } else {
        let (idx, _) = predicted_counts
            .iter()
            .enumerate()
            .max_by_key(|&(_, c)| *c)
            .unwrap_or((0, &0));
        Some([AgeGroup::Kids, AgeGroup::Youth, AgeGroup::Adult][idx])
    };
    let stability =
        modal_tier.map(|m| predicted_counts[tier_idx(m)] as f32 / predicted_total as f32);

    let expected_accuracy = expected
        .filter(|_| predicted_total > 0)
        .map(|e| predicted_counts[tier_idx(e)] as f32 / predicted_total as f32);

    let f0_min = f0s.iter().copied().reduce(f32::min);
    let f0_max = f0s.iter().copied().reduce(f32::max);
    let voiced_ms_median = median_f32(&mut voiced).map(|v| v.round() as u32);

    let mut advice = Vec::new();
    if total == 0 {
        advice.push("No utterances were analysed.".to_string());
    }
    if let Some(n) = gate_failures.get("retry:too_short") {
        advice.push(format!(
            "{n}/{total} captures failed the voiced-duration gate (min_voiced_ms={}, median voiced_ms={}). \
             Speak a longer phrase (>= {} ms of speech), or lower [age_ai].min_voiced_ms if your usual wake phrase is shorter.",
            cfg.min_voiced_ms,
            voiced_ms_median.unwrap_or(0),
            cfg.min_voiced_ms
        ));
    }
    if let Some(n) = gate_failures.get("retry:too_noisy") {
        advice.push(format!(
            "{n}/{total} captures were too noisy (min_snr_db={}). Move closer to the mic or reduce background noise.",
            cfg.min_snr_db
        ));
    }
    if let Some(n) = gate_failures.get("retry:too_quiet") {
        advice.push(format!(
            "{n}/{total} captures were too quiet (min_rms_level={}). Raise mic gain or speak closer.",
            cfg.min_rms_level
        ));
    }
    if let Some(n) = gate_failures.get("retry:clipped") {
        advice.push(format!(
            "{n}/{total} captures clipped (max_clipping_ratio={}). Lower mic gain.",
            cfg.max_clipping_ratio
        ));
    }
    if with_features > 0 && low_confidence * 10 >= with_features * 3 {
        advice.push(format!(
            "{low_confidence}/{with_features} analysed captures were low-confidence (threshold {} + margin >= 0.15); \
             the app will ask you to tap your age card. Share this report so thresholds can be tuned to your voice.",
            cfg.low_confidence_threshold
        ));
    }
    if let Some(s) = stability
        && s < 0.9
        && predicted_total >= 3
    {
        advice.push(format!(
            "Predictions flipped between tiers (only {:.0}% matched the modal tier {}). \
             Your F0 is probably near a tier boundary; share this report to tune the prototypes.",
            s * 100.0,
            tier_short(modal_tier)
        ));
    }
    if let (Some(exp), Some(acc)) = (expected, expected_accuracy)
        && acc < 0.9
    {
        advice.push(format!(
            "Only {:.0}% of predictions matched the expected tier {} (modal prediction: {}).",
            acc * 100.0,
            tier_short(Some(exp)),
            tier_short(modal_tier)
        ));
    }
    if advice.is_empty() && total > 0 {
        advice.push(
            "Looks stable: no gate failures, tier flips, or low-confidence clusters detected."
                .to_string(),
        );
    }

    CalibrationSummary {
        total,
        with_features,
        routed,
        low_confidence,
        gate_failures,
        predicted_counts,
        modal_tier,
        stability,
        expected,
        expected_accuracy,
        f0_median_hz: median_f32(&mut f0s),
        f0_min_hz: f0_min,
        f0_max_hz: f0_max,
        vtl_median_cm: median_f32(&mut vtls),
        margin_median: median_f32(&mut margins),
        voiced_ms_median,
        advice,
    }
}

/// Render the per-utterance metric table.
#[must_use]
pub fn render_table(rows: &[CalibrationRow]) -> String {
    let mut out = String::new();
    out.push_str(
        " #  source           voiced   snr   rms    f0med  f0iqr    F1    F2    F3   vtl  disp frm  P(K/Y/A)           conf  marg gate             pred   routed\n",
    );
    for r in rows {
        let src: String = r.source.chars().take(15).collect();
        let feat = match &r.features {
            Some(f) => format!(
                "{:>6.1} {:>6.1} {:>5.0} {:>5.0} {:>5.0} {:>5.1} {:>5.0} {:>3}",
                f.f0_median,
                f.f0_iqr,
                f.f1_hz,
                f.f2_hz,
                f.f3_hz,
                f.vtl_cm,
                f.formant_dispersion_hz,
                f.formant_frames_used
            ),
            None => format!(
                "{:>6} {:>6} {:>5} {:>5} {:>5} {:>5} {:>5} {:>3}",
                "-", "-", "-", "-", "-", "-", "-", "-"
            ),
        };
        out.push_str(&format!(
            "{:>2}  {:<15} {:>5}ms {:>5.1} {:>5.3} {} {:.2}/{:.2}/{:.2}  {:>5.2} {:>5.2} {:<16} {:<6} {}\n",
            r.index,
            src,
            r.voiced_ms,
            r.snr_db,
            r.rms_level,
            feat,
            r.probs[0],
            r.probs[1],
            r.probs[2],
            r.confidence,
            r.margin,
            r.gate,
            tier_short(r.predicted),
            tier_short(r.routed),
        ));
    }
    out
}

/// Render the summary block.
#[must_use]
pub fn render_summary(s: &CalibrationSummary) -> String {
    let fmt_opt =
        |v: Option<f32>, unit: &str| v.map_or_else(|| "-".to_string(), |x| format!("{x:.1}{unit}"));
    let mut out = String::new();
    out.push_str("--- Summary ---\n");
    out.push_str(&format!(
        "utterances={} with_features={} routed_without_asking={} low_confidence={}\n",
        s.total, s.with_features, s.routed, s.low_confidence
    ));
    out.push_str(&format!(
        "predicted Kids/Youth/Adult = {}/{}/{}  modal={}  stability={}\n",
        s.predicted_counts[0],
        s.predicted_counts[1],
        s.predicted_counts[2],
        tier_short(s.modal_tier),
        s.stability
            .map_or_else(|| "-".to_string(), |v| format!("{:.0}%", v * 100.0))
    ));
    if let Some(exp) = s.expected {
        out.push_str(&format!(
            "expected={} accuracy={}\n",
            tier_short(Some(exp)),
            s.expected_accuracy
                .map_or_else(|| "-".to_string(), |v| format!("{:.0}%", v * 100.0))
        ));
    }
    out.push_str(&format!(
        "f0_median={} (min {} / max {})  vtl_median={}  margin_median={}  voiced_ms_median={}\n",
        fmt_opt(s.f0_median_hz, " Hz"),
        fmt_opt(s.f0_min_hz, ""),
        fmt_opt(s.f0_max_hz, ""),
        fmt_opt(s.vtl_median_cm, " cm"),
        s.margin_median
            .map_or_else(|| "-".to_string(), |v| format!("{v:.2}")),
        s.voiced_ms_median
            .map_or_else(|| "-".to_string(), |v| format!("{v}"))
    ));
    if !s.gate_failures.is_empty() {
        let items: Vec<String> = s
            .gate_failures
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        out.push_str(&format!("gate failures: {}\n", items.join(", ")));
    }
    out.push_str("Advice:\n");
    for a in &s.advice {
        out.push_str(&format!("  - {a}\n"));
    }
    out
}

struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => thread::park(),
        }
    }
}

fn analyse_wav_files(
    opts: &CalibrationOptions,
    strict: &AgeClassifier,
    permissive: &AgeClassifier,
) -> Result<Vec<CalibrationRow>, String> {
    let mut rows = Vec::new();
    for (i, path) in opts.wav_files.iter().enumerate() {
        let bytes = std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
        let (pcm, sr) =
            parse_wav_pcm_mono_i16(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        if sr != 16_000 {
            return Err(format!(
                "{}: expected 16000 Hz mono WAV, got {sr} Hz (resample with `sox in.wav -r 16000 -c 1 out.wav`)",
                path.display()
            ));
        }
        let samples: Vec<f32> = pcm.iter().map(|&s| f32::from(s) / 32768.0).collect();
        let audio = captured_audio_from_samples(&samples);
        let name = path.file_name().map_or_else(
            || path.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        rows.push(analyze_capture(
            strict,
            permissive,
            &audio,
            i + 1,
            name,
            opts.expect,
        ));
    }
    Ok(rows)
}

fn record_from_microphone(
    cfg: &AppConfig,
    opts: &CalibrationOptions,
    strict: &AgeClassifier,
    permissive: &AgeClassifier,
) -> Result<Vec<CalibrationRow>, String> {
    let vad: Option<Box<dyn VadBackend>> =
        match SherpaSileroVad::try_load(&cfg.paths.models_dir, &cfg.audio, &cfg.ai) {
            Ok(Some(v)) => {
                println!("VAD: Silero (same as the app)");
                Some(Box::new(v))
            }
            _ => {
                println!(
                    "VAD: energy fallback (Silero model not found under {})",
                    cfg.paths.models_dir.display()
                );
                None
            }
        };
    let handle = AudioHandle::spawn(&cfg.audio, vad, cfg.ai.tts_cache_max_bytes);
    let health = handle.health();
    if !health.input_ok {
        handle.shutdown();
        return Err(format!(
            "no working audio input device opened (input_device='{}'). \
             Check `audio_test --list` and [audio].input_device in config.toml.",
            cfg.audio.input_device
        ));
    }
    if !health.output_ok {
        let _ = block_on(handle.set_muted(true));
    }

    let max_duration_ms = opts
        .max_secs
        .map_or(cfg.audio.max_command_duration_ms, |s| {
            s.saturating_mul(1000)
        });
    let mut rows = Vec::new();
    for i in 1..=opts.count {
        println!(
            "[{i}/{}] Speak a short sentence now (e.g. \"Thiruvalluvar AI Tamil\")...",
            opts.count
        );
        match block_on(handle.start_capture(CaptureMode::VadCommand { max_duration_ms })) {
            Ok(audio) => {
                let row = analyze_capture(
                    strict,
                    permissive,
                    &audio,
                    i,
                    "mic".to_string(),
                    opts.expect,
                );
                print!(
                    "{}",
                    render_table(std::slice::from_ref(&row))
                        .lines()
                        .skip(1)
                        .collect::<Vec<_>>()
                        .join("\n")
                );
                println!();
                rows.push(row);
            }
            Err(err) => eprintln!("  capture failed: {err}"),
        }
        if i < opts.count {
            thread::sleep(PAUSE_BETWEEN_CAPTURES);
        }
    }
    handle.shutdown();
    Ok(rows)
}

/// Full calibration report (rows + summary).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CalibrationReport {
    pub rows: Vec<CalibrationRow>,
    pub summary: CalibrationSummary,
}

/// Run a calibration session (microphone or WAV files) and return the report.
pub fn run_age_calibration(
    cfg: &AppConfig,
    opts: &CalibrationOptions,
) -> Result<CalibrationReport, String> {
    let strict = AgeClassifier::new(cfg.age_ai.clone());
    let permissive = AgeClassifier::new(permissive_config(&cfg.age_ai));
    let rows = if opts.wav_files.is_empty() {
        record_from_microphone(cfg, opts, &strict, &permissive)?
    } else {
        analyse_wav_files(opts, &strict, &permissive)?
    };
    let summary = summarize(&rows, &cfg.age_ai, opts.expect);
    Ok(CalibrationReport { rows, summary })
}

/// Complete CLI entry point shared by `raspi-thiruvalluvar --calibrate-age` and
/// `ai_cli calibrate-age`. Returns the process exit code.
#[must_use]
pub fn execute_calibration_cli(cfg: &AppConfig, opts: &CalibrationOptions) -> i32 {
    let a = &cfg.age_ai;
    println!("=== Voice Age calibration ===");
    println!(
        "Active [age_ai]: min_voiced_ms={} min_snr_db={} max_clipping_ratio={} min_rms_level={} low_confidence_threshold={} (+ margin >= 0.15) f0_offset_hz={} vtl_offset_cm={}",
        a.min_voiced_ms,
        a.min_snr_db,
        a.max_clipping_ratio,
        a.min_rms_level,
        a.low_confidence_threshold,
        a.f0_offset_hz,
        a.vtl_offset_cm
    );
    println!("Only numeric metrics are shown/stored; no audio is saved.\n");
    println!(
        " #  source           voiced   snr   rms    f0med  f0iqr    F1    F2    F3   vtl  disp frm  P(K/Y/A)           conf  marg gate             pred   routed"
    );

    let report = match run_age_calibration(cfg, opts) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("calibrate-age error: {err}");
            return 1;
        }
    };

    if !opts.wav_files.is_empty() {
        print!(
            "{}",
            render_table(&report.rows)
                .lines()
                .skip(1)
                .collect::<Vec<_>>()
                .join("\n")
        );
        println!();
    }
    println!();
    print!("{}", render_summary(&report.summary));

    if let Some(path) = &opts.json_out {
        match serde_json::to_string_pretty(&report) {
            Ok(json) => {
                if let Err(err) = std::fs::write(path, json) {
                    eprintln!("failed to write {}: {err}", path.display());
                    return 1;
                }
                println!("Wrote metrics JSON to {}", path.display());
            }
            Err(err) => {
                eprintln!("failed to serialise report: {err}");
                return 1;
            }
        }
    }
    if report.rows.is_empty() { 1 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_vowel(
        f0_hz: f32,
        formants_hz: [f32; 3],
        duration_ms: u32,
        amplitude: f32,
    ) -> Vec<f32> {
        use std::f64::consts::PI;
        let total = (duration_ms as usize * 16_000) / 1000;
        let fs = 16_000.0_f64;
        let bw = [70.0_f64, 100.0, 140.0];
        let mut r = [0.0; 3];
        let mut c = [0.0; 3];
        let mut g = [0.0; 3];
        for i in 0..3 {
            let rad = (-PI * bw[i] / fs).exp();
            let th = 2.0 * PI * f64::from(formants_hz[i]) / fs;
            let a1 = 2.0 * rad * th.cos();
            let a2 = rad * rad;
            r[i] = a2;
            c[i] = a1;
            g[i] = 1.0 - a1 + a2;
        }
        let (mut gl, mut y1, mut y2, mut phase) = (0.0_f64, [0.0_f64; 3], [0.0_f64; 3], 0.0_f64);
        let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
        let mut out = Vec::with_capacity(total);
        for n in 0..total {
            let t = n as f64 / fs;
            phase += f64::from(f0_hz) * (1.0 + 0.012 * (2.0 * PI * 4.5 * t).sin()) / fs;
            let pulse = if phase >= 1.0 {
                phase -= 1.0;
                1.0
            } else {
                0.0
            };
            // Light deterministic aspiration noise, as in real speech.
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let noise = ((rng >> 11) as f64) / ((1_u64 << 53) as f64) * 2.0 - 1.0;
            gl = 0.95 * gl + 0.05 * (pulse + 0.01 * noise);
            let mut y = gl;
            for i in 0..3 {
                let next = g[i] * y + c[i] * y1[i] - r[i] * y2[i];
                y2[i] = y1[i];
                y1[i] = next;
                y = next;
            }
            out.push(y as f32);
        }
        let rms = frame_rms(&out).max(1e-6);
        out.iter().map(|s| s * amplitude / rms).collect()
    }

    fn quiet_lead_in(ms: usize, rms: f32) -> Vec<f32> {
        let mut state = 0x1234_5678_9ABC_DEF0_u64;
        (0..ms * 16)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (((state >> 11) as f32) / ((1_u64 << 53) as f32) * 2.0 - 1.0) * rms
            })
            .collect()
    }

    #[test]
    fn arg_parser_accepts_all_flags_and_rejects_bad_input() {
        let o = parse_calibration_args([
            "--count",
            "5",
            "--expect",
            "Adult",
            "--wav",
            "a.wav",
            "--wav",
            "b.wav",
            "--json",
            "out.json",
            "--max-secs",
            "6",
        ])
        .unwrap();
        assert_eq!(o.count, 5);
        assert_eq!(o.expect, Some(AgeGroup::Adult));
        assert_eq!(o.wav_files.len(), 2);
        assert_eq!(o.json_out, Some(PathBuf::from("out.json")));
        assert_eq!(o.max_secs, Some(6));

        assert_eq!(
            parse_calibration_args(Vec::<&str>::new()).unwrap(),
            CalibrationOptions::default()
        );
        assert!(parse_calibration_args(["--count", "0"]).is_err());
        assert!(parse_calibration_args(["--count", "99"]).is_err());
        assert!(parse_calibration_args(["--expect", "elder"]).is_err());
        assert!(parse_calibration_args(["--wav"]).is_err());
        assert!(parse_calibration_args(["--bogus"]).is_err());
        assert_eq!(parse_tier("teen"), Some(AgeGroup::Youth));
    }

    #[test]
    fn wav_path_derives_voiced_audio_and_reports_metrics() {
        let mut samples = quiet_lead_in(300, 0.0008);
        samples.extend(synth_vowel(145.0, [600.0, 1700.0, 2700.0], 1800, 0.08));
        samples.extend(quiet_lead_in(200, 0.0008));

        let audio = captured_audio_from_samples(&samples);
        assert!(audio.voiced_ms >= 1500, "voiced_ms={}", audio.voiced_ms);
        assert!(audio.snr_db > 12.0, "snr={}", audio.snr_db);
        assert!(!audio.pre_roll_noise_16k.is_empty());

        let cfg = AgeAiConfig::default();
        let strict = AgeClassifier::new(cfg.clone());
        let permissive = AgeClassifier::new(permissive_config(&cfg));
        let row = analyze_capture(
            &strict,
            &permissive,
            &audio,
            1,
            "t.wav".into(),
            Some(AgeGroup::Adult),
        );
        let f = row.features.as_ref().expect("features extracted");
        assert!((f.f0_median - 145.0).abs() < 15.0, "f0={}", f.f0_median);
        assert!(f.f1_hz > 0.0 && f.f2_hz > f.f1_hz && f.f3_hz > f.f2_hz);
        assert!(row.probs.iter().sum::<f32>() > 0.99);
        assert!(row.predicted.is_some());
    }

    #[test]
    fn rejected_capture_still_exposes_raw_metrics_via_permissive_pass() {
        let mut samples = quiet_lead_in(300, 0.0008);
        samples.extend(synth_vowel(200.0, [650.0, 1900.0, 3000.0], 800, 0.08));
        let audio = captured_audio_from_samples(&samples);
        assert!(audio.voiced_ms < 1200);

        let cfg = AgeAiConfig::default();
        let strict = AgeClassifier::new(cfg.clone());
        let permissive = AgeClassifier::new(permissive_config(&cfg));
        let row = analyze_capture(&strict, &permissive, &audio, 1, "short.wav".into(), None);
        assert_eq!(row.gate, "retry:too_short");
        assert!(row.routed.is_none());
        assert!(
            row.features.is_some(),
            "permissive pass must still expose metrics"
        );

        let summary = summarize(&[row], &cfg, None);
        assert_eq!(summary.gate_failures.get("retry:too_short"), Some(&1));
        assert!(summary.advice.iter().any(|a| a.contains("min_voiced_ms")));
    }

    #[test]
    fn silence_yields_no_voiced_frames_and_no_features() {
        let audio = captured_audio_from_samples(&quiet_lead_in(1500, 0.0005));
        assert_eq!(audio.voiced_ms, 0);
        let cfg = AgeAiConfig::default();
        let strict = AgeClassifier::new(cfg.clone());
        let permissive = AgeClassifier::new(permissive_config(&cfg));
        let row = analyze_capture(&strict, &permissive, &audio, 1, "silence".into(), None);
        assert!(row.features.is_none());
        assert!(row.gate.starts_with("retry:"));
        assert!(captured_audio_from_samples(&[]).voiced_ms == 0);
    }

    fn fake_row(index: usize, predicted: AgeGroup, gate: &str, f0: f32) -> CalibrationRow {
        CalibrationRow {
            index,
            source: "mic".into(),
            expected: Some(AgeGroup::Adult),
            voiced_ms: 1500,
            snr_db: 20.0,
            rms_level: 0.05,
            clipping_ratio: 0.0,
            gate: gate.into(),
            features: Some(CalibrationFeatures {
                f0_median: f0,
                f0_iqr: 10.0,
                f1_hz: 600.0,
                f2_hz: 1700.0,
                f3_hz: 2700.0,
                vtl_cm: 16.0,
                formant_dispersion_hz: 1050.0,
                formant_frames_used: 12,
                spectral_centroid_hz: 1200.0,
                spectral_tilt_db: -7.0,
                hnr_db: 15.0,
            }),
            probs: [0.1, 0.2, 0.7],
            confidence: 0.7,
            margin: 0.5,
            predicted: Some(predicted),
            routed: (gate == "accepted").then_some(predicted),
        }
    }

    #[test]
    fn summary_flags_tier_flips_and_wrong_expected_tier() {
        let rows = vec![
            fake_row(1, AgeGroup::Adult, "accepted", 140.0),
            fake_row(2, AgeGroup::Youth, "low_confidence", 165.0),
            fake_row(3, AgeGroup::Youth, "low_confidence", 170.0),
            fake_row(4, AgeGroup::Youth, "accepted", 168.0),
        ];
        let s = summarize(&rows, &AgeAiConfig::default(), Some(AgeGroup::Adult));
        assert_eq!(s.predicted_counts, [0, 3, 1]);
        assert_eq!(s.modal_tier, Some(AgeGroup::Youth));
        assert_eq!(s.expected_accuracy, Some(0.25));
        assert_eq!(s.low_confidence, 2);
        assert_eq!(s.routed, 2);
        assert_eq!(s.f0_min_hz, Some(140.0));
        assert_eq!(s.f0_max_hz, Some(170.0));
        assert!(
            s.advice
                .iter()
                .any(|a| a.contains("matched the expected tier"))
        );
        assert!(s.advice.iter().any(|a| a.contains("low-confidence")));
        let text = render_summary(&s);
        assert!(text.contains("modal=Youth") && text.contains("accuracy=25%"));
        assert!(render_table(&rows).contains("low_confidence"));
    }

    #[test]
    fn stable_run_reports_looks_stable_and_json_serialises() {
        let rows: Vec<_> = (1..=5)
            .map(|i| fake_row(i, AgeGroup::Adult, "accepted", 138.0 + i as f32))
            .collect();
        let s = summarize(&rows, &AgeAiConfig::default(), Some(AgeGroup::Adult));
        assert_eq!(s.stability, Some(1.0));
        assert_eq!(s.expected_accuracy, Some(1.0));
        assert!(s.advice.iter().any(|a| a.contains("Looks stable")));
        let json = serde_json::to_string(&CalibrationReport { rows, summary: s }).unwrap();
        assert!(json.contains("\"f0_median\"") && json.contains("\"adult\""));
        assert!(!json.contains("samples_16k"));
    }
}
