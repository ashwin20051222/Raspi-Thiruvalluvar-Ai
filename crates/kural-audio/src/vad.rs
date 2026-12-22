use crate::dsp::{TARGET_SAMPLE_RATE_HZ, VadBandpassFilter};
use crate::error::AudioError;
use crate::types::{CapturedAudio, VadBackend};
use kural_core::CaptureMode;
use std::collections::VecDeque;

/// Number of `16 kHz` mono samples per VAD analysis frame (`32 ms`).
pub const FRAME_SAMPLES_16K: usize = 512;

/// Number of `16 kHz` mono samples retained in the pre-roll circular buffer (`350 ms`).
pub const PRE_ROLL_SAMPLES_16K: usize = 5600;

const FRAME_DURATION_MS: u32 = 32;
const DEFAULT_THRESHOLD_RATIO: f32 = 2.5;
const INITIAL_NOISE_FLOOR_RMS: f32 = 0.003;
const MIN_NOISE_FLOOR_RMS: f32 = 0.0015;
const MAX_NOISE_FLOOR_RMS: f32 = 0.15;
const ZCR_MIN_SPEECH: f32 = 0.008;
const ZCR_MAX_SPEECH: f32 = 0.45;
const CLIPPING_THRESHOLD: f32 = 0.99;
const MAX_NOISE_HISTORY_SAMPLES: usize = 160_000;
/// Rolling minimum-statistics window (~2.0 s @ 32 ms/frame) preventing noise-floor freeze.
const RECENT_RMS_WINDOW: usize = 64;
/// Wait at least ~5.12 s (`160` frames @ `32 ms`) of stationary elevated energy while not in speech
/// before raising the ambient noise floor, so continuous speech never poisons the noise floor.
const SUSTAINED_ELEVATED_MIN_FRAMES: u32 = 160;
const SUSTAINED_WINDOW_MIN_LEN: usize = 16;
const SUSTAINED_STATIONARY_RATIO: f32 = 1.45;
/// Onset confirmation requires `2` of the last `3` frames voiced (`64–96 ms`).
const ONSET_WINDOW_FRAMES: usize = 3;
const ONSET_REQUIRED_VOICED: usize = 2;
/// Silence-reset hysteresis requires `>= 2` consecutive voiced frames (`64 ms`).
const SILENCE_RESET_REQUIRED_VOICED: u8 = 2;

/// Pure-Rust adaptive energy and zero-crossing-rate fallback VAD with parallel `100–4800 Hz`
/// bandpass sidechain and slow minimum-statistics noise-floor tracking.
#[derive(Debug, Clone)]
pub struct EnergyZcrVad {
    threshold_ratio: f32,
    noise_floor_rms: f32,
    bandpass: VadBandpassFilter,
    recent_rms: VecDeque<f32>,
    sustained_elevated_frames: u32,
    in_speech: bool,
}

impl EnergyZcrVad {
    /// Construct an energy + ZCR VAD with the given energy-to-noise threshold ratio.
    #[must_use]
    pub fn new(threshold_ratio: f32) -> Self {
        let valid_ratio = if threshold_ratio.is_finite() && threshold_ratio > 0.0 {
            threshold_ratio
        } else {
            DEFAULT_THRESHOLD_RATIO
        };
        Self {
            threshold_ratio: valid_ratio,
            noise_floor_rms: INITIAL_NOISE_FLOOR_RMS,
            bandpass: VadBandpassFilter::new(TARGET_SAMPLE_RATE_HZ),
            recent_rms: VecDeque::with_capacity(RECENT_RMS_WINDOW),
            sustained_elevated_frames: 0,
            in_speech: false,
        }
    }

    /// Notify the detector whether the caller is currently inside an active utterance.
    /// When `true`, upward ambient noise-floor adaptation is frozen so continuous speech
    /// never spikes the floor mid-utterance.
    pub fn set_in_speech(&mut self, in_speech: bool) {
        self.in_speech = in_speech;
        if in_speech {
            self.sustained_elevated_frames = 0;
        }
    }

    /// Return the current adaptive ambient noise floor RMS estimate.
    #[must_use]
    pub fn noise_floor_rms(&self) -> f32 {
        self.noise_floor_rms
    }

    fn record_recent_rms(&mut self, rms: f32) {
        if !rms.is_finite() {
            return;
        }
        if self.recent_rms.len() == RECENT_RMS_WINDOW {
            self.recent_rms.pop_front();
        }
        self.recent_rms.push_back(rms);
    }

    fn recent_rms_quantiles(&self) -> Option<(f32, f32)> {
        if self.recent_rms.len() < SUSTAINED_WINDOW_MIN_LEN {
            return None;
        }
        let mut sorted: Vec<f32> = self.recent_rms.iter().copied().collect();
        sorted.sort_by(f32::total_cmp);
        let q10_idx = ((sorted.len() - 1) * 10) / 100;
        let q90_idx = ((sorted.len() - 1) * 90) / 100;
        Some((sorted[q10_idx], sorted[q90_idx]))
    }

    fn adapt_noise_floor(&mut self, rms: f32) {
        if !rms.is_finite() {
            return;
        }
        let updated = if rms < self.noise_floor_rms {
            0.85 * self.noise_floor_rms + 0.15 * rms
        } else {
            let capped_target = rms.min(self.noise_floor_rms * 2.0).min(MAX_NOISE_FLOOR_RMS);
            0.92 * self.noise_floor_rms + 0.08 * capped_target
        };
        if updated.is_finite() {
            self.noise_floor_rms = updated.clamp(MIN_NOISE_FLOOR_RMS, MAX_NOISE_FLOOR_RMS);
        }
    }

    fn adapt_noise_floor_sustained(&mut self, q10: f32) {
        if !q10.is_finite() || q10 <= self.noise_floor_rms {
            return;
        }
        let target = q10.min(MAX_NOISE_FLOOR_RMS);
        let updated = 0.90 * self.noise_floor_rms + 0.10 * target;
        if updated.is_finite() {
            self.noise_floor_rms = updated.clamp(MIN_NOISE_FLOOR_RMS, MAX_NOISE_FLOOR_RMS);
        }
    }
}

impl Default for EnergyZcrVad {
    fn default() -> Self {
        Self::new(DEFAULT_THRESHOLD_RATIO)
    }
}

impl VadBackend for EnergyZcrVad {
    fn reset(&mut self) {
        self.noise_floor_rms = INITIAL_NOISE_FLOOR_RMS;
        self.bandpass.reset();
        self.recent_rms.clear();
        self.sustained_elevated_frames = 0;
        self.in_speech = false;
    }

    fn speech_probability(&mut self, frame_512_16k: &[f32]) -> Result<f32, AudioError> {
        if frame_512_16k.len() != FRAME_SAMPLES_16K {
            return Err(AudioError::StreamError(format!(
                "expected {FRAME_SAMPLES_16K} samples per VAD frame, got {}",
                frame_512_16k.len()
            )));
        }

        // Parallel 100–4800 Hz speech-band sidechain: keeps wideband audio untouched for STT/age.
        let mut filtered = [0.0_f32; FRAME_SAMPLES_16K];
        self.bandpass.process_into(frame_512_16k, &mut filtered);

        let rms = compute_rms(&filtered);
        let zcr = compute_zcr(&filtered);
        let zcr_in_speech_band = (ZCR_MIN_SPEECH..=ZCR_MAX_SPEECH).contains(&zcr);

        self.record_recent_rms(rms);

        let floor = self.noise_floor_rms.max(MIN_NOISE_FLOOR_RMS);
        let ratio = if rms.is_finite() { rms / floor } else { 0.0 };

        // Ratios below threshold_ratio stay cleanly <= 0.38 (well below 0.42 / 0.45 thresholds).
        let energy_score = if ratio >= self.threshold_ratio {
            let excess = (ratio - self.threshold_ratio) / self.threshold_ratio;
            (0.55 + 0.45 * (excess / (1.0 + excess))).clamp(0.55, 1.0)
        } else {
            let norm = (ratio / self.threshold_ratio).clamp(0.0, 1.0);
            (0.38 * norm * norm).clamp(0.0, 0.38)
        };

        // Adapt ambient noise floor normally when quiescent; otherwise only raise it after >= 5.1 s
        // of stationary elevated energy while NOT in speech, using q10 so continuous speech can never
        // poison the noise floor while steady room fan/AC noise can still adapt.
        if !zcr_in_speech_band || ratio < self.threshold_ratio {
            self.sustained_elevated_frames = 0;
            self.adapt_noise_floor(rms);
        } else if !self.in_speech {
            self.sustained_elevated_frames = self.sustained_elevated_frames.saturating_add(1);
            if self.sustained_elevated_frames >= SUSTAINED_ELEVATED_MIN_FRAMES
                && let Some((q10, q90)) = self.recent_rms_quantiles()
                && q90 <= q10 * SUSTAINED_STATIONARY_RATIO
            {
                self.adapt_noise_floor_sustained(q10);
            }
        } else {
            self.sustained_elevated_frames = 0;
        }

        let prob = if zcr_in_speech_band {
            energy_score
        } else {
            energy_score * 0.25
        };

        Ok(if prob.is_finite() {
            prob.clamp(0.0, 1.0)
        } else {
            0.0
        })
    }
}

/// Incremental outcome emitted after feeding a `512`-sample frame into [`UtteranceFramer`].
#[derive(Debug, Clone, PartialEq)]
pub enum FrameAction {
    KeepWaiting,
    CaptureComplete(CapturedAudio),
    TimedOut,
}

/// Stateful `16 kHz` utterance accumulator supporting fixed-window age sampling and VAD-gated commands.
#[derive(Debug, Clone)]
pub struct UtteranceFramer {
    mode: CaptureMode,
    vad_threshold: f32,
    listening_timeout_ms: u32,
    trailing_silence_ms: u32,
    pre_roll: VecDeque<f32>,
    samples_16k: Vec<f32>,
    speech_only_16k: Vec<f32>,
    pre_roll_noise_16k: Vec<f32>,
    trailing_noise_16k: Vec<f32>,
    in_speech: bool,
    onset_history: VecDeque<bool>,
    onset_pending: VecDeque<(Vec<f32>, bool)>,
    consecutive_voiced_in_speech: u8,
    total_wait_ms: u32,
    voiced_ms: u32,
    capture_elapsed_ms: u32,
    silence_after_speech_ms: u32,
    finished: bool,
}

impl UtteranceFramer {
    /// Create a new utterance framer for `mode` with VAD threshold and timing limits.
    #[must_use]
    pub fn new(
        mode: CaptureMode,
        vad_threshold: f32,
        listening_timeout_ms: u32,
        trailing_silence_ms: u32,
    ) -> Self {
        let valid_threshold = if vad_threshold.is_finite() {
            vad_threshold.clamp(0.0, 1.0)
        } else {
            0.5
        };
        Self {
            mode,
            vad_threshold: valid_threshold,
            listening_timeout_ms,
            trailing_silence_ms,
            pre_roll: VecDeque::with_capacity(PRE_ROLL_SAMPLES_16K),
            samples_16k: Vec::new(),
            speech_only_16k: Vec::new(),
            pre_roll_noise_16k: Vec::new(),
            trailing_noise_16k: Vec::new(),
            in_speech: false,
            onset_history: VecDeque::with_capacity(ONSET_WINDOW_FRAMES),
            onset_pending: VecDeque::with_capacity(ONSET_WINDOW_FRAMES),
            consecutive_voiced_in_speech: 0,
            total_wait_ms: 0,
            voiced_ms: 0,
            capture_elapsed_ms: 0,
            silence_after_speech_ms: 0,
            finished: false,
        }
    }

    /// Return `true` once voiced speech onset has been detected in the current capture.
    #[must_use]
    pub fn is_capturing_speech(&self) -> bool {
        self.in_speech
    }

    /// Process a single `512`-sample (`32 ms`) `16 kHz` frame through `vad`.
    pub fn feed_512_frame(
        &mut self,
        frame: &[f32],
        vad: &mut dyn VadBackend,
    ) -> Result<FrameAction, AudioError> {
        if self.finished {
            return Err(AudioError::StreamError(
                "utterance framer already finished".to_string(),
            ));
        }
        if frame.len() != FRAME_SAMPLES_16K {
            return Err(AudioError::StreamError(format!(
                "expected {FRAME_SAMPLES_16K} samples per VAD frame, got {}",
                frame.len()
            )));
        }

        let mut sanitized = [0.0_f32; FRAME_SAMPLES_16K];
        let clean_frame: &[f32] = if frame.iter().all(|s| s.is_finite()) {
            frame
        } else {
            for (dst, &src) in sanitized.iter_mut().zip(frame.iter()) {
                *dst = sanitize_sample(src);
            }
            &sanitized
        };

        let raw_prob = vad.speech_probability(clean_frame)?;
        let prob = if raw_prob.is_finite() {
            raw_prob.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let is_voiced = prob >= self.vad_threshold;

        match self.mode {
            CaptureMode::FixedAgeSample { duration_ms } => {
                self.feed_continuous_window(clean_frame, is_voiced, duration_ms)
            }
            CaptureMode::VadCommand { max_duration_ms } => {
                self.feed_vad_command(clean_frame, is_voiced, max_duration_ms)
            }
            CaptureMode::PushToTalk { max_duration_ms } => {
                self.feed_continuous_window(clean_frame, is_voiced, max_duration_ms)
            }
        }
    }

    /// Finish an active capture immediately (used when a Push-to-Talk button is released),
    /// appending any remaining `< 512`-sample finite tail before computing acoustic metrics.
    pub fn finish_now_with_tail(&mut self, tail: &[f32]) -> CapturedAudio {
        if !tail.is_empty() && !self.finished {
            self.samples_16k.reserve(tail.len());
            for &sample in tail {
                self.samples_16k.push(sanitize_sample(sample));
            }
        }
        self.finished = true;
        self.finalize_capture()
    }

    fn feed_continuous_window(
        &mut self,
        frame: &[f32],
        is_voiced: bool,
        duration_ms: u32,
    ) -> Result<FrameAction, AudioError> {
        self.samples_16k.extend_from_slice(frame);
        self.capture_elapsed_ms = self.capture_elapsed_ms.saturating_add(FRAME_DURATION_MS);

        if is_voiced {
            self.in_speech = true;
            self.voiced_ms = self.voiced_ms.saturating_add(FRAME_DURATION_MS);
            self.speech_only_16k.extend_from_slice(frame);
        } else {
            self.push_noise_frame(frame);
        }

        if self.capture_elapsed_ms >= duration_ms {
            self.finished = true;
            Ok(FrameAction::CaptureComplete(self.finalize_capture()))
        } else {
            Ok(FrameAction::KeepWaiting)
        }
    }

    fn feed_vad_command(
        &mut self,
        frame: &[f32],
        is_voiced: bool,
        max_duration_ms: u32,
    ) -> Result<FrameAction, AudioError> {
        if !self.in_speech {
            if self.onset_history.len() == ONSET_WINDOW_FRAMES {
                self.onset_history.pop_front();
            }
            self.onset_history.push_back(is_voiced);
            let voiced_in_window = self.onset_history.iter().filter(|&&v| v).count();

            if is_voiced || !self.onset_pending.is_empty() {
                self.onset_pending.push_back((frame.to_vec(), is_voiced));
                if voiced_in_window >= ONSET_REQUIRED_VOICED {
                    self.in_speech = true;
                    let pending_samples = self.onset_pending.len() * FRAME_SAMPLES_16K;
                    self.samples_16k
                        .reserve(self.pre_roll.len() + pending_samples);
                    self.samples_16k.extend(self.pre_roll.drain(..));
                    while let Some((pframe, pvoiced)) = self.onset_pending.pop_front() {
                        self.samples_16k.extend_from_slice(&pframe);
                        self.capture_elapsed_ms =
                            self.capture_elapsed_ms.saturating_add(FRAME_DURATION_MS);
                        if pvoiced {
                            self.speech_only_16k.extend_from_slice(&pframe);
                            self.voiced_ms = self.voiced_ms.saturating_add(FRAME_DURATION_MS);
                        }
                    }
                    self.onset_history.clear();
                    self.consecutive_voiced_in_speech = SILENCE_RESET_REQUIRED_VOICED;
                    self.silence_after_speech_ms = 0;

                    if self.capture_elapsed_ms >= max_duration_ms {
                        self.finished = true;
                        return Ok(FrameAction::CaptureComplete(self.finalize_capture()));
                    }
                    return Ok(FrameAction::KeepWaiting);
                }

                // If the candidate window drained without confirming onset, demote pending frames to pre-roll/noise.
                if voiced_in_window == 0 {
                    while let Some((pframe, _)) = self.onset_pending.pop_front() {
                        self.push_pre_roll(&pframe);
                        self.push_noise_frame(&pframe);
                    }
                }

                self.total_wait_ms = self.total_wait_ms.saturating_add(FRAME_DURATION_MS);
                if self.total_wait_ms >= self.listening_timeout_ms {
                    self.finished = true;
                    return Ok(FrameAction::TimedOut);
                }
                return Ok(FrameAction::KeepWaiting);
            }

            self.push_pre_roll(frame);
            self.push_noise_frame(frame);
            self.total_wait_ms = self.total_wait_ms.saturating_add(FRAME_DURATION_MS);

            if self.total_wait_ms >= self.listening_timeout_ms {
                self.finished = true;
                return Ok(FrameAction::TimedOut);
            }
            return Ok(FrameAction::KeepWaiting);
        }

        self.samples_16k.extend_from_slice(frame);
        self.capture_elapsed_ms = self.capture_elapsed_ms.saturating_add(FRAME_DURATION_MS);

        if is_voiced {
            self.voiced_ms = self.voiced_ms.saturating_add(FRAME_DURATION_MS);
            self.speech_only_16k.extend_from_slice(frame);
            self.consecutive_voiced_in_speech = self.consecutive_voiced_in_speech.saturating_add(1);
            if self.silence_after_speech_ms == 0
                || self.consecutive_voiced_in_speech >= SILENCE_RESET_REQUIRED_VOICED
            {
                self.silence_after_speech_ms = 0;
            } else {
                // Single isolated voiced frame during trailing silence (e.g. 32 ms click/pop):
                // do not reset silence_after_speech_ms until a second consecutive voiced frame arrives.
                self.silence_after_speech_ms = self
                    .silence_after_speech_ms
                    .saturating_add(FRAME_DURATION_MS);
            }
        } else {
            self.consecutive_voiced_in_speech = 0;
            self.silence_after_speech_ms = self
                .silence_after_speech_ms
                .saturating_add(FRAME_DURATION_MS);
            // Skip the first 96 ms of post-speech unvoiced frames so speech decay does not skew the floor.
            if self.silence_after_speech_ms >= 96 {
                Self::push_capped_noise_frame(&mut self.trailing_noise_16k, frame);
            }
        }

        if self.silence_after_speech_ms >= self.trailing_silence_ms
            || self.capture_elapsed_ms >= max_duration_ms
        {
            self.finished = true;
            Ok(FrameAction::CaptureComplete(self.finalize_capture()))
        } else {
            Ok(FrameAction::KeepWaiting)
        }
    }

    fn push_pre_roll(&mut self, frame: &[f32]) {
        for &s in frame {
            if self.pre_roll.len() == PRE_ROLL_SAMPLES_16K {
                self.pre_roll.pop_front();
            }
            self.pre_roll.push_back(s);
        }
    }

    fn push_noise_frame(&mut self, frame: &[f32]) {
        Self::push_capped_noise_frame(&mut self.pre_roll_noise_16k, frame);
    }

    fn push_capped_noise_frame(buf: &mut Vec<f32>, frame: &[f32]) {
        let remaining = MAX_NOISE_HISTORY_SAMPLES.saturating_sub(buf.len());
        if remaining >= frame.len() {
            buf.extend_from_slice(frame);
        } else if remaining > 0 {
            buf.extend_from_slice(&frame[..remaining]);
        }
    }

    fn finalize_capture(&mut self) -> CapturedAudio {
        let samples_16k = std::mem::take(&mut self.samples_16k);
        let speech_only_16k = std::mem::take(&mut self.speech_only_16k);
        let pre_roll_noise_16k = std::mem::take(&mut self.pre_roll_noise_16k);
        let trailing_noise_16k = std::mem::take(&mut self.trailing_noise_16k);

        let active_speech = if !speech_only_16k.is_empty() {
            speech_only_16k.as_slice()
        } else {
            samples_16k.as_slice()
        };
        let rms_level = compute_rms(active_speech);
        let clipping_ratio = compute_clipping_ratio(&samples_16k);
        let snr_db = compute_snr_db(
            rms_level,
            active_speech,
            &pre_roll_noise_16k,
            &trailing_noise_16k,
        );

        CapturedAudio {
            samples_16k,
            speech_only_16k,
            pre_roll_noise_16k,
            voiced_ms: self.voiced_ms,
            snr_db,
            clipping_ratio,
            rms_level,
        }
    }
}

fn sanitize_sample(sample: f32) -> f32 {
    if sample.is_finite() { sample } else { 0.0 }
}

fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = f64::from(sanitize_sample(s));
            v * v
        })
        .sum();
    let rms = (sum_sq / (samples.len() as f64)).sqrt() as f32;
    if rms.is_finite() { rms } else { 0.0 }
}

fn compute_zcr(samples: &[f32]) -> f32 {
    if samples.len() < 2 {
        return 0.0;
    }
    let mut crossings = 0usize;
    let mut prev_nonneg = sanitize_sample(samples[0]) >= 0.0;
    for &raw in &samples[1..] {
        let cur_nonneg = sanitize_sample(raw) >= 0.0;
        if cur_nonneg != prev_nonneg {
            crossings += 1;
        }
        prev_nonneg = cur_nonneg;
    }
    crossings as f32 / (samples.len() - 1) as f32
}

fn compute_clipping_ratio(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let clipped = samples
        .iter()
        .filter(|&&s| !s.is_finite() || s.abs() >= CLIPPING_THRESHOLD)
        .count();
    clipped as f32 / samples.len() as f32
}

fn frame_rms_quantile(samples: &[f32], numerator: usize, denominator: usize) -> Option<f32> {
    if samples.len() < FRAME_SAMPLES_16K || denominator == 0 {
        return None;
    }
    let mut frame_rms: Vec<f32> = samples
        .chunks_exact(FRAME_SAMPLES_16K)
        .map(compute_rms)
        .filter(|r| r.is_finite())
        .collect();
    if frame_rms.is_empty() {
        return None;
    }
    frame_rms.sort_by(f32::total_cmp);
    let idx = ((frame_rms.len() - 1) * numerator) / denominator;
    Some(frame_rms[idx])
}

fn noise_quantile_rms(samples: &[f32]) -> Option<f32> {
    if samples.is_empty() {
        return None;
    }
    Some(frame_rms_quantile(samples, 1, 4).unwrap_or_else(|| compute_rms(samples)))
}

fn compute_snr_db(
    signal_rms: f32,
    active_speech: &[f32],
    pre_roll_noise: &[f32],
    trailing_noise: &[f32],
) -> f32 {
    let speech_rms = signal_rms.max(frame_rms_quantile(active_speech, 3, 4).unwrap_or(0.0));
    if !speech_rms.is_finite() || speech_rms <= 1e-6 {
        return 0.0;
    }
    let pre_q25 = noise_quantile_rms(pre_roll_noise);
    let trail_q25 = noise_quantile_rms(trailing_noise);
    let noise_rms = match (pre_q25, trail_q25) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => 1e-3_f32,
    }
    .max(1e-5);
    let snr = 20.0 * (speech_rms / noise_rms).log10();
    if snr.is_finite() {
        snr.clamp(-60.0, 80.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn sine_frame(freq_hz: f32, amplitude: f32, frame_idx: usize) -> Vec<f32> {
        let sample_offset = frame_idx * FRAME_SAMPLES_16K;
        (0..FRAME_SAMPLES_16K)
            .map(|i| {
                let t = (sample_offset + i) as f32 / 16_000.0;
                amplitude * (2.0 * PI * freq_hz * t).sin()
            })
            .collect()
    }

    #[test]
    fn listening_timeout_triggers_timed_out_on_silence() {
        let mut vad = EnergyZcrVad::default();
        let mut framer = UtteranceFramer::new(
            CaptureMode::VadCommand {
                max_duration_ms: 5000,
            },
            0.5,
            320,
            850,
        );
        let silence = vec![0.0_f32; FRAME_SAMPLES_16K];

        // 9 frames = 288 ms (< 320 ms)
        for _ in 0..9 {
            let action = framer.feed_512_frame(&silence, &mut vad).expect("feed");
            assert_eq!(action, FrameAction::KeepWaiting);
            assert!(!framer.is_capturing_speech());
        }

        // 10th frame = 320 ms (>= 320 ms)
        let action = framer.feed_512_frame(&silence, &mut vad).expect("feed");
        assert_eq!(action, FrameAction::TimedOut);
        assert!(!framer.is_capturing_speech());
    }

    #[test]
    fn pre_roll_350ms_is_preserved_ahead_of_speech_onset() {
        let mut vad = EnergyZcrVad::default();
        let mut framer = UtteranceFramer::new(
            CaptureMode::VadCommand {
                max_duration_ms: 5000,
            },
            0.5,
            5000,
            1400,
        );

        // Feed 14 distinct silent/quiet frames (7168 > 5600 samples total) so circular buffer wraps.
        // Tag each waiting frame with tiny distinguishable DC-free micro-marker well below VAD floor.
        for frame_idx in 0..14 {
            let marker = (frame_idx as f32 + 1.0) * 1e-5;
            let quiet_frame = vec![marker; FRAME_SAMPLES_16K];
            let action = framer
                .feed_512_frame(&quiet_frame, &mut vad)
                .expect("quiet frame");
            assert_eq!(action, FrameAction::KeepWaiting);
        }

        // Feed 2 voiced frames (350 Hz vowel-like sine at 0.15 amplitude) to confirm 2-of-3 onset.
        for idx in 0..2 {
            let speech = sine_frame(350.0, 0.15, idx);
            let action = framer
                .feed_512_frame(&speech, &mut vad)
                .expect("speech frame");
            assert_eq!(action, FrameAction::KeepWaiting);
            assert_eq!(framer.is_capturing_speech(), idx == 1);
        }

        // Feed up to 48 silent frames (44 * 32 = 1408 ms >= 1400 ms, allowing IIR bandpass decay).
        let silence = vec![0.0_f32; FRAME_SAMPLES_16K];
        let mut final_capture = None;
        let mut trailing_frames = 0_usize;
        for _ in 0..48 {
            trailing_frames += 1;
            match framer.feed_512_frame(&silence, &mut vad).expect("trailing") {
                FrameAction::KeepWaiting => {}
                FrameAction::CaptureComplete(c) => {
                    final_capture = Some(c);
                    break;
                }
                FrameAction::TimedOut => panic!("unexpected timeout after speech"),
            }
        }

        let captured = final_capture.expect("capture should complete");
        // Expected samples: 5600 pre-roll + (2 speech + trailing_frames) * 512.
        assert_eq!(PRE_ROLL_SAMPLES_16K, 5600);
        assert_eq!(
            captured.samples_16k.len(),
            PRE_ROLL_SAMPLES_16K + (2 + trailing_frames) * FRAME_SAMPLES_16K
        );
        // The first sample of pre-roll comes from frame_idx 3 (7168 - 5600 = 1568 -> frame 3).
        assert!((captured.samples_16k[0] - 4.0e-5).abs() < 1e-7);
        assert_eq!(captured.pre_roll_noise_16k.len(), 14 * FRAME_SAMPLES_16K);
        assert!(
            (2 * FRAME_SAMPLES_16K..=4 * FRAME_SAMPLES_16K)
                .contains(&captured.speech_only_16k.len()),
            "expected 2-4 voiced frames (including up to 2 IIR decay frames), got {}",
            captured.speech_only_16k.len() / FRAME_SAMPLES_16K
        );
        assert!((64..=128).contains(&captured.voiced_ms));
        assert!(captured.snr_db > 20.0);
    }

    #[test]
    fn slow_speech_with_1_2s_inter_word_pause_is_not_cut_off() {
        let mut vad = EnergyZcrVad::default();
        let mut framer = UtteranceFramer::new(
            CaptureMode::VadCommand {
                max_duration_ms: 9000,
            },
            0.42,
            7000,
            1450,
        );

        // 14 quiet frames (7168 samples > 5600 pre-roll) fill the 350 ms circular buffer.
        let silence = vec![0.0_f32; FRAME_SAMPLES_16K];
        for _ in 0..14 {
            assert_eq!(
                framer.feed_512_frame(&silence, &mut vad).unwrap(),
                FrameAction::KeepWaiting
            );
            assert!(!framer.is_capturing_speech());
        }

        // Word 1: 4 voiced frames (128 ms; confirms 2-of-3 onset on frame 2).
        for idx in 0..4 {
            let speech = sine_frame(350.0, 0.15, idx);
            assert_eq!(
                framer.feed_512_frame(&speech, &mut vad).unwrap(),
                FrameAction::KeepWaiting
            );
            assert_eq!(framer.is_capturing_speech(), idx >= 1);
        }

        // 1.2s inter-word pause: 38 * 32 ms = 1216 ms (well below 1450 ms trailing silence).
        for _ in 0..38 {
            assert_eq!(
                framer.feed_512_frame(&silence, &mut vad).unwrap(),
                FrameAction::KeepWaiting
            );
        }

        // Word 2: 4 voiced frames (128 ms).
        for idx in 0..4 {
            let speech = sine_frame(440.0, 0.15, idx);
            assert_eq!(
                framer.feed_512_frame(&speech, &mut vad).unwrap(),
                FrameAction::KeepWaiting
            );
        }

        // Trailing silence: 45 frames = 1440 ms (< 1450 ms) keeps waiting; completes within 46-49 frames (allowing IIR decay).
        for _ in 0..45 {
            assert_eq!(
                framer.feed_512_frame(&silence, &mut vad).unwrap(),
                FrameAction::KeepWaiting
            );
        }
        let mut completed = None;
        let mut extra_frames = 0_usize;
        for _ in 0..4 {
            extra_frames += 1;
            match framer.feed_512_frame(&silence, &mut vad).unwrap() {
                FrameAction::KeepWaiting => {}
                FrameAction::CaptureComplete(c) => {
                    completed = Some(c);
                    break;
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        let captured = completed.expect("expected CaptureComplete after trailing silence");
        assert_eq!(PRE_ROLL_SAMPLES_16K, 5600);
        assert!((8 * 32..=12 * 32).contains(&captured.voiced_ms));
        assert!(
            (8 * FRAME_SAMPLES_16K..=12 * FRAME_SAMPLES_16K)
                .contains(&captured.speech_only_16k.len())
        );
        assert_eq!(
            captured.samples_16k.len(),
            PRE_ROLL_SAMPLES_16K + (4 + 38 + 4 + 45 + extra_frames) * FRAME_SAMPLES_16K
        );
    }

    #[test]
    fn trailing_silence_850ms_auto_stops_vad_command() {
        let mut vad = EnergyZcrVad::default();
        let mut framer = UtteranceFramer::new(
            CaptureMode::VadCommand {
                max_duration_ms: 7000,
            },
            0.5,
            5000,
            850,
        );

        // Start directly with speech (4 frames = 128 ms).
        for idx in 0..4 {
            let speech = sine_frame(440.0, 0.2, idx);
            assert_eq!(
                framer.feed_512_frame(&speech, &mut vad).unwrap(),
                FrameAction::KeepWaiting
            );
        }

        // Brief pause of 10 frames (320 ms < 850 ms) followed by resumed speech must not stop early.
        let silence = vec![0.0_f32; FRAME_SAMPLES_16K];
        for _ in 0..10 {
            assert_eq!(
                framer.feed_512_frame(&silence, &mut vad).unwrap(),
                FrameAction::KeepWaiting
            );
        }
        // Two consecutive resumed voiced frames (64 ms) reset trailing silence hysteresis.
        let resumed0 = sine_frame(520.0, 0.2, 0);
        let resumed1 = sine_frame(520.0, 0.2, 1);
        assert_eq!(
            framer.feed_512_frame(&resumed0, &mut vad).unwrap(),
            FrameAction::KeepWaiting
        );
        assert_eq!(
            framer.feed_512_frame(&resumed1, &mut vad).unwrap(),
            FrameAction::KeepWaiting
        );

        // Now 26 frames (832 ms) still keep waiting; completes within 27-29 frames (allowing IIR decay).
        for _ in 0..26 {
            assert_eq!(
                framer.feed_512_frame(&silence, &mut vad).unwrap(),
                FrameAction::KeepWaiting
            );
        }
        let mut completed = None;
        for _ in 0..3 {
            match framer.feed_512_frame(&silence, &mut vad).unwrap() {
                FrameAction::KeepWaiting => {}
                FrameAction::CaptureComplete(c) => {
                    completed = Some(c);
                    break;
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        let captured = completed.expect("expected CaptureComplete");
        assert!((6 * 32..=8 * 32).contains(&captured.voiced_ms));
        assert!(
            (6 * FRAME_SAMPLES_16K..=8 * FRAME_SAMPLES_16K)
                .contains(&captured.speech_only_16k.len())
        );
        assert!(captured.rms_level > 0.1);
        assert_eq!(captured.clipping_ratio, 0.0);
    }

    #[test]
    fn vad_command_stops_at_max_duration_ms() {
        let mut vad = EnergyZcrVad::default();
        let mut framer = UtteranceFramer::new(
            CaptureMode::VadCommand {
                max_duration_ms: 160,
            },
            0.5,
            5000,
            850,
        );

        // 4 voiced frames = 128 ms (< 160 ms), 5th voiced frame = 160 ms (>= 160 ms).
        for idx in 0..4 {
            let speech = sine_frame(300.0, 0.15, idx);
            assert_eq!(
                framer.feed_512_frame(&speech, &mut vad).unwrap(),
                FrameAction::KeepWaiting
            );
        }
        let speech = sine_frame(300.0, 0.15, 4);
        match framer.feed_512_frame(&speech, &mut vad).unwrap() {
            FrameAction::CaptureComplete(captured) => {
                assert_eq!(captured.voiced_ms, 160);
                assert_eq!(captured.samples_16k.len(), 5 * FRAME_SAMPLES_16K);
            }
            other => panic!("expected CaptureComplete at max_duration_ms, got {other:?}"),
        }
    }

    #[test]
    fn fixed_age_sample_captures_full_duration_and_speech_only_frames() {
        let mut vad = EnergyZcrVad::default();
        let mut framer = UtteranceFramer::new(
            CaptureMode::FixedAgeSample { duration_ms: 640 },
            0.5,
            500,
            850,
        );

        let silence = vec![0.0_f32; FRAME_SAMPLES_16K];
        // 5 silent + 10 voiced + 5 silent = 20 frames = 640 ms.
        for _ in 0..5 {
            assert_eq!(
                framer.feed_512_frame(&silence, &mut vad).unwrap(),
                FrameAction::KeepWaiting
            );
            assert!(!framer.is_capturing_speech());
        }
        for idx in 0..10 {
            let speech = sine_frame(250.0, 0.18, idx);
            assert_eq!(
                framer.feed_512_frame(&speech, &mut vad).unwrap(),
                FrameAction::KeepWaiting
            );
            assert!(framer.is_capturing_speech());
        }
        let mut completed = None;
        for _ in 0..5 {
            match framer.feed_512_frame(&silence, &mut vad).unwrap() {
                FrameAction::KeepWaiting => {}
                FrameAction::CaptureComplete(c) => {
                    completed = Some(c);
                }
                FrameAction::TimedOut => panic!("FixedAgeSample must never time out"),
            }
        }

        let captured = completed.expect("FixedAgeSample should complete at 640 ms");
        assert_eq!(captured.samples_16k.len(), 20 * FRAME_SAMPLES_16K);
        // Allow up to 1 frame of 4th-order IIR bandpass decay ringdown after the abrupt sine cutoff.
        assert!(
            (10 * FRAME_SAMPLES_16K..=11 * FRAME_SAMPLES_16K)
                .contains(&captured.speech_only_16k.len()),
            "expected 10-11 voiced frames, got {}",
            captured.speech_only_16k.len() / FRAME_SAMPLES_16K
        );
        assert!(
            (9 * FRAME_SAMPLES_16K..=10 * FRAME_SAMPLES_16K)
                .contains(&captured.pre_roll_noise_16k.len())
        );
        assert!((320..=352).contains(&captured.voiced_ms));
        assert!(captured.snr_db > 30.0);
    }

    #[test]
    fn energy_zcr_vad_rejects_out_of_band_zcr_and_adapts_noise_floor() {
        let mut vad = EnergyZcrVad::default();

        // Sub-speech 50 Hz rumble has ZCR ~0.006 (< 0.02), must stay below 0.5 even at high amplitude.
        let rumble = sine_frame(50.0, 0.3, 0);
        let rumble_prob = vad.speech_probability(&rumble).unwrap();
        assert!(rumble_prob < 0.5, "50 Hz rumble prob was {rumble_prob}");

        // High-frequency 7000 Hz hiss has ZCR ~0.875 (> 0.45), must stay below 0.5.
        let hiss = sine_frame(7000.0, 0.3, 0);
        let hiss_prob = vad.speech_probability(&hiss).unwrap();
        assert!(hiss_prob < 0.5, "7 kHz hiss prob was {hiss_prob}");

        // Reset and check downward noise-floor adaptation on digital silence.
        vad.reset();
        let initial_floor = vad.noise_floor_rms();
        let silence = vec![0.0_f32; FRAME_SAMPLES_16K];
        for _ in 0..10 {
            let p = vad.speech_probability(&silence).unwrap();
            assert_eq!(p, 0.0);
        }
        assert!(vad.noise_floor_rms() < initial_floor);
        assert!(vad.noise_floor_rms() >= MIN_NOISE_FLOOR_RMS);

        // Valid vowel-band 440 Hz tone triggers speech probability >= 0.5.
        let vowel = sine_frame(440.0, 0.12, 0);
        let vowel_prob = vad.speech_probability(&vowel).unwrap();
        assert!(vowel_prob >= 0.5, "440 Hz vowel prob was {vowel_prob}");
    }

    #[test]
    fn non_finite_samples_are_guarded_in_vad_and_framer() {
        let mut vad = EnergyZcrVad::new(f32::NAN);
        let mut toxic = vec![f32::NAN; FRAME_SAMPLES_16K];
        toxic[0] = f32::INFINITY;
        toxic[1] = f32::NEG_INFINITY;

        let prob = vad.speech_probability(&toxic).unwrap();
        assert!(prob.is_finite());
        assert_eq!(prob, 0.0);
        assert!(vad.noise_floor_rms().is_finite());

        let mut framer = UtteranceFramer::new(
            CaptureMode::FixedAgeSample { duration_ms: 32 },
            f32::NAN,
            500,
            850,
        );
        match framer.feed_512_frame(&toxic, &mut vad).unwrap() {
            FrameAction::CaptureComplete(captured) => {
                assert!(captured.samples_16k.iter().all(|s| s.is_finite()));
                assert!(captured.rms_level.is_finite());
                assert!(captured.snr_db.is_finite());
                assert!(captured.clipping_ratio.is_finite());
            }
            other => panic!("expected CaptureComplete, got {other:?}"),
        }
    }

    #[test]
    fn invalid_frame_length_returns_stream_error() {
        let mut vad = EnergyZcrVad::default();
        let short = vec![0.0_f32; 256];
        assert!(matches!(
            vad.speech_probability(&short),
            Err(AudioError::StreamError(_))
        ));

        let mut framer = UtteranceFramer::new(
            CaptureMode::VadCommand {
                max_duration_ms: 1000,
            },
            0.5,
            500,
            850,
        );
        assert!(matches!(
            framer.feed_512_frame(&short, &mut vad),
            Err(AudioError::StreamError(_))
        ));
    }

    #[test]
    fn fixed_age_sample_snr_resists_vad_onset_lag_and_transient_spikes() {
        struct LaggyVad {
            lag_frames: usize,
        }
        impl VadBackend for LaggyVad {
            fn reset(&mut self) {}
            fn speech_probability(&mut self, frame_512_16k: &[f32]) -> Result<f32, AudioError> {
                if compute_rms(frame_512_16k) < 0.05 {
                    return Ok(0.0);
                }
                if self.lag_frames > 0 {
                    self.lag_frames -= 1;
                    return Ok(0.0);
                }
                Ok(0.95)
            }
        }

        let mut vad = LaggyVad { lag_frames: 4 };
        let mut framer = UtteranceFramer::new(
            CaptureMode::FixedAgeSample {
                duration_ms: 56 * FRAME_DURATION_MS,
            },
            0.5,
            500,
            850,
        );

        // 12 quiet ambient frames + 4 loud speech-onset frames missed due to VAD lag + 40 speech frames.
        for idx in 0..12 {
            let ambient = sine_frame(120.0, 0.005, idx);
            assert_eq!(
                framer.feed_512_frame(&ambient, &mut vad).unwrap(),
                FrameAction::KeepWaiting
            );
        }
        let mut completed = None;
        for idx in 0..44 {
            let speech = sine_frame(240.0, 0.15, idx);
            match framer.feed_512_frame(&speech, &mut vad).unwrap() {
                FrameAction::KeepWaiting => {}
                FrameAction::CaptureComplete(c) => {
                    completed = Some(c);
                }
                FrameAction::TimedOut => panic!("FixedAgeSample must never time out"),
            }
        }

        let captured = completed.expect("FixedAgeSample should complete");
        assert!(
            captured.snr_db > 18.0,
            "expected quantile SNR > 18 dB despite 4 onset lag frames, got {:.2} dB",
            captured.snr_db
        );
    }

    #[test]
    fn fixed_age_sample_snr_still_rejects_steady_loud_background_noise() {
        struct ThresholdVad;
        impl VadBackend for ThresholdVad {
            fn reset(&mut self) {}
            fn speech_probability(&mut self, frame_512_16k: &[f32]) -> Result<f32, AudioError> {
                Ok(if compute_rms(frame_512_16k) >= 0.10 {
                    0.95
                } else {
                    0.0
                })
            }
        }

        let mut vad = ThresholdVad;
        let mut framer = UtteranceFramer::new(
            CaptureMode::FixedAgeSample {
                duration_ms: 40 * FRAME_DURATION_MS,
            },
            0.5,
            500,
            850,
        );

        for idx in 0..15 {
            let loud_noise = sine_frame(300.0, 0.09, idx);
            assert_eq!(
                framer.feed_512_frame(&loud_noise, &mut vad).unwrap(),
                FrameAction::KeepWaiting
            );
        }
        let mut completed = None;
        for idx in 0..25 {
            let speech_over_noise = sine_frame(300.0, 0.15, idx);
            match framer.feed_512_frame(&speech_over_noise, &mut vad).unwrap() {
                FrameAction::KeepWaiting => {}
                FrameAction::CaptureComplete(c) => {
                    completed = Some(c);
                }
                FrameAction::TimedOut => panic!("FixedAgeSample must never time out"),
            }
        }

        let captured = completed.expect("FixedAgeSample should complete");
        assert!(
            captured.snr_db < 8.0,
            "expected steady loud background noise to stay below 8 dB, got {:.2} dB",
            captured.snr_db
        );
    }

    #[test]
    fn push_to_talk_ignores_silence_and_completes_on_release_or_max_cap() {
        struct ZeroVad;
        impl VadBackend for ZeroVad {
            fn reset(&mut self) {}
            fn speech_probability(&mut self, _frame_512_16k: &[f32]) -> Result<f32, AudioError> {
                Ok(0.0)
            }
        }

        let mut vad = ZeroVad;
        let mut framer = UtteranceFramer::new(
            CaptureMode::PushToTalk {
                max_duration_ms: 5 * FRAME_DURATION_MS,
            },
            0.5,
            64,
            96,
        );

        // Even with zero-prob silence past listening_timeout_ms (64ms) and trailing_silence_ms (96ms),
        // PushToTalk must continue recording until released or max_duration_ms.
        for idx in 0..4 {
            let frame = sine_frame(220.0, 0.25, idx);
            assert_eq!(
                framer.feed_512_frame(&frame, &mut vad).unwrap(),
                FrameAction::KeepWaiting
            );
        }

        // Release early with a 120-sample tail.
        let tail = vec![0.1_f32; 120];
        let captured = framer.finish_now_with_tail(&tail);
        assert_eq!(captured.samples_16k.len(), 4 * FRAME_SAMPLES_16K + 120);

        // If held continuously to max_duration_ms, PushToTalk auto-completes on the cap frame.
        let mut capped_framer = UtteranceFramer::new(
            CaptureMode::PushToTalk {
                max_duration_ms: 3 * FRAME_DURATION_MS,
            },
            0.5,
            32,
            32,
        );
        for idx in 0..2 {
            assert_eq!(
                capped_framer
                    .feed_512_frame(&sine_frame(220.0, 0.2, idx), &mut vad)
                    .unwrap(),
                FrameAction::KeepWaiting
            );
        }
        match capped_framer
            .feed_512_frame(&sine_frame(220.0, 0.2, 2), &mut vad)
            .unwrap()
        {
            FrameAction::CaptureComplete(c) => {
                assert_eq!(c.samples_16k.len(), 3 * FRAME_SAMPLES_16K);
            }
            other => panic!("expected CaptureComplete at max_duration_ms, got {other:?}"),
        }
    }

    #[test]
    fn immediate_speech_onset_uses_trailing_silence_for_positive_snr() {
        struct OnsetScriptedVad {
            frame_idx: usize,
        }
        impl VadBackend for OnsetScriptedVad {
            fn reset(&mut self) {}
            fn speech_probability(&mut self, _frame_512_16k: &[f32]) -> Result<f32, AudioError> {
                let p = if (2..42).contains(&self.frame_idx) {
                    0.95
                } else {
                    0.05
                };
                self.frame_idx += 1;
                Ok(p)
            }
        }

        let mut vad = OnsetScriptedVad { frame_idx: 0 };
        let mut framer = UtteranceFramer::new(
            CaptureMode::VadCommand {
                max_duration_ms: 10_000,
            },
            0.5,
            3000,
            800,
        );

        let mut completed = None;
        for idx in 0..67 {
            let frame = if idx < 42 {
                // First 2 frames look unvoiced to VAD (attack/onset), causing loud pre_roll_noise.
                let amp = if idx < 2 { 0.30 } else { 0.20 };
                sine_frame(140.0, amp, idx)
            } else {
                // Trailing quiet silence after speech ends.
                sine_frame(60.0, 0.008, idx)
            };
            match framer.feed_512_frame(&frame, &mut vad).unwrap() {
                FrameAction::KeepWaiting => {}
                FrameAction::CaptureComplete(c) => {
                    completed = Some(c);
                    break;
                }
                FrameAction::TimedOut => panic!("unexpected timeout"),
            }
        }

        let captured = completed.expect("capture should complete after trailing silence");
        assert!(
            captured.snr_db > 15.0,
            "trailing silence should recover positive SNR even with loud onset pre_roll, got {:.2} dB",
            captured.snr_db
        );
    }

    #[test]
    fn energy_zcr_vad_adapts_out_of_step_noise_jump_and_stays_below_0_45_under_ratio() {
        let mut vad = EnergyZcrVad::default();
        // Prime with quiet ambient frames so floor drops near MIN_NOISE_FLOOR_RMS.
        let quiet = vec![0.001_f32; FRAME_SAMPLES_16K];
        for _ in 0..10 {
            let _ = vad.speech_probability(&quiet).unwrap();
        }
        let low_floor = vad.noise_floor_rms();

        // Sub-threshold speech-band frame (ratio ~2.3x < 2.5x) must stay cleanly < 0.45.
        let sub_amp = low_floor * 2.33 * std::f32::consts::SQRT_2;
        let sub_frame = sine_frame(500.0, sub_amp, 0);
        let sub_prob = vad.speech_probability(&sub_frame).unwrap();
        assert!(
            sub_prob < 0.42,
            "sub-threshold ratio=2.33 prob must stay < 0.42, got {sub_prob}"
        );

        // Sudden sustained stationary fan/AC noise jump over 5+ s (240 frames = 7.68 s)
        // must adapt upward and unfreeze while not in speech.
        let mut last_prob = 1.0_f32;
        for idx in 0..240 {
            let fan_noise = sine_frame(450.0, 0.04, idx);
            last_prob = vad.speech_probability(&fan_noise).unwrap();
        }
        assert!(
            vad.noise_floor_rms() > low_floor * 4.0,
            "noise floor should track sustained stationary noise jump upward, stayed at {}",
            vad.noise_floor_rms()
        );
        assert!(
            last_prob < 0.5,
            "VAD remained frozen voiced after sustained noise jump (last_prob={last_prob})"
        );
    }

    #[test]
    fn quiet_continuous_speech_does_not_creep_noise_floor() {
        // 1. 3.5 s (110 frames @ 32 ms) of quiet continuous speech must NEVER creep noise_floor_rms.
        let mut vad = EnergyZcrVad::default();
        let initial_floor = vad.noise_floor_rms();
        let mut min_prob = 1.0_f32;
        for idx in 0..110 {
            let frame = sine_frame(180.0, 0.025, idx);
            let p = vad.speech_probability(&frame).unwrap();
            if idx >= 1 {
                min_prob = min_prob.min(p);
            }
        }
        assert_eq!(
            vad.noise_floor_rms(),
            initial_floor,
            "noise floor crept during 3.5 s continuous speech"
        );
        assert!(
            min_prob >= 0.55,
            "speech probability dropped mid-utterance during 3.5 s quiet speech (min={min_prob:.3})"
        );

        // 2. Explicit set_in_speech(true) freezes noise floor even over 8 s (250 frames).
        let mut vad2 = EnergyZcrVad::default();
        let floor2 = vad2.noise_floor_rms();
        vad2.set_in_speech(true);
        for idx in 0..250 {
            let frame = sine_frame(110.0, 0.025, idx);
            let p = vad2.speech_probability(&frame).unwrap();
            if idx >= 2 {
                assert!(p >= 0.55, "prob dropped at frame {idx}: {p:.3}");
            }
        }
        assert_eq!(vad2.noise_floor_rms(), floor2);

        // 3. Modulated speech over 8 s (250 frames) without set_in_speech still resists floor creep.
        let mut vad3 = EnergyZcrVad::default();
        let floor3 = vad3.noise_floor_rms();
        for idx in 0..250 {
            let amp = if (idx / 5) % 2 == 0 { 0.02 } else { 0.08 };
            let frame = sine_frame(180.0, amp, idx);
            let _ = vad3.speech_probability(&frame).unwrap();
        }
        assert_eq!(
            vad3.noise_floor_rms(),
            floor3,
            "modulated continuous speech must not poison noise floor"
        );
    }

    #[test]
    fn male_female_and_child_voices_trigger_vad_cleanly() {
        for (label, freq_hz, amp) in [
            ("quiet male 110 Hz", 110.0_f32, 0.025_f32),
            ("normal male 110 Hz", 110.0, 0.12),
            ("quiet female 220 Hz", 220.0, 0.02),
            ("normal female 220 Hz", 220.0, 0.12),
            ("quiet child 320 Hz", 320.0, 0.02),
            ("normal child 320 Hz", 320.0, 0.12),
        ] {
            let mut vad = EnergyZcrVad::default();
            let mut peak_prob = 0.0_f32;
            for idx in 0..4 {
                let frame = sine_frame(freq_hz, amp, idx);
                let p = vad.speech_probability(&frame).unwrap();
                peak_prob = peak_prob.max(p);
            }
            assert!(
                peak_prob >= 0.55,
                "{label} failed to trigger VAD cleanly (peak_prob={peak_prob:.3})"
            );
        }
    }

    #[test]
    fn pauses_600ms_and_900ms_survive_1400ms_and_1500ms_survives_2000ms_practice() {
        let silence = vec![0.0_f32; FRAME_SAMPLES_16K];

        // 1. 600 ms (19 frames) and 900 ms (29 frames) pauses survive 1400 ms trailing silence.
        for (pause_frames, label) in [(19usize, "600ms"), (29usize, "900ms")] {
            let mut vad = EnergyZcrVad::default();
            let mut framer = UtteranceFramer::new(
                CaptureMode::VadCommand {
                    max_duration_ms: 10_000,
                },
                0.45,
                5_000,
                1_400,
            );
            for idx in 0..4 {
                assert_eq!(
                    framer
                        .feed_512_frame(&sine_frame(220.0, 0.15, idx), &mut vad)
                        .unwrap(),
                    FrameAction::KeepWaiting
                );
            }
            for _ in 0..pause_frames {
                assert_eq!(
                    framer.feed_512_frame(&silence, &mut vad).unwrap(),
                    FrameAction::KeepWaiting,
                    "{label} pause cut off early at 1400 ms trailing silence"
                );
            }
            for idx in 0..4 {
                assert_eq!(
                    framer
                        .feed_512_frame(&sine_frame(260.0, 0.15, idx), &mut vad)
                        .unwrap(),
                    FrameAction::KeepWaiting
                );
            }
            assert!(framer.is_capturing_speech());
        }

        // 2. 1500 ms (47 frames) Adi 1 <-> Adi 2 pause survives 2000 ms Practice trailing silence.
        let mut vad = EnergyZcrVad::default();
        let mut framer = UtteranceFramer::new(
            CaptureMode::VadCommand {
                max_duration_ms: 14_000,
            },
            0.45,
            5_000,
            2_000,
        );
        for idx in 0..4 {
            assert_eq!(
                framer
                    .feed_512_frame(&sine_frame(220.0, 0.15, idx), &mut vad)
                    .unwrap(),
                FrameAction::KeepWaiting
            );
        }
        for _ in 0..47 {
            assert_eq!(
                framer.feed_512_frame(&silence, &mut vad).unwrap(),
                FrameAction::KeepWaiting,
                "1500 ms Adi 1 <-> Adi 2 pause cut off early at 2000 ms Practice trailing silence"
            );
        }
        for idx in 0..4 {
            assert_eq!(
                framer
                    .feed_512_frame(&sine_frame(260.0, 0.15, idx), &mut vad)
                    .unwrap(),
                FrameAction::KeepWaiting
            );
        }
        assert!(framer.is_capturing_speech());
    }

    #[test]
    fn isolated_32ms_click_does_not_trigger_onset_or_reset_trailing_silence() {
        struct ClickVad {
            frame_idx: usize,
            clicks: Vec<usize>,
            speech_range: std::ops::Range<usize>,
        }
        impl VadBackend for ClickVad {
            fn reset(&mut self) {
                self.frame_idx = 0;
            }
            fn speech_probability(&mut self, _frame_512_16k: &[f32]) -> Result<f32, AudioError> {
                let idx = self.frame_idx;
                self.frame_idx += 1;
                if self.clicks.contains(&idx) || self.speech_range.contains(&idx) {
                    Ok(0.95)
                } else {
                    Ok(0.05)
                }
            }
        }

        // Single 32 ms click before speech must NOT trigger onset.
        let mut vad = ClickVad {
            frame_idx: 0,
            clicks: vec![2, 16], // click at 2 (during wait), click at 16 (during trailing silence)
            speech_range: 8..12, // real speech burst (4 frames = 128 ms)
        };
        let mut framer = UtteranceFramer::new(
            CaptureMode::VadCommand {
                max_duration_ms: 5000,
            },
            0.5,
            5000,
            320, // 10 frames trailing silence
        );

        let silence = vec![0.0_f32; FRAME_SAMPLES_16K];
        let tone = sine_frame(440.0, 0.15, 0);

        for idx in 0..8 {
            let f = if idx == 2 { &tone } else { &silence };
            assert_eq!(
                framer.feed_512_frame(f, &mut vad).unwrap(),
                FrameAction::KeepWaiting
            );
            assert!(
                !framer.is_capturing_speech(),
                "isolated 32 ms click at frame {idx} must not confirm speech onset"
            );
        }

        // Real speech burst (frames 8..12) confirms onset on 2nd voiced frame (frame 9, 2-of-3).
        for idx in 8..12 {
            assert_eq!(
                framer.feed_512_frame(&tone, &mut vad).unwrap(),
                FrameAction::KeepWaiting
            );
            assert_eq!(framer.is_capturing_speech(), idx >= 9);
        }

        // Trailing silence with an isolated 32 ms click at frame 16 must STILL complete at frame 21 (10th frame after speech).
        let mut completed_at = None;
        for idx in 12..30 {
            let f = if idx == 16 { &tone } else { &silence };
            match framer.feed_512_frame(f, &mut vad).unwrap() {
                FrameAction::KeepWaiting => {}
                FrameAction::CaptureComplete(_) => {
                    completed_at = Some(idx);
                    break;
                }
                FrameAction::TimedOut => panic!("unexpected timeout"),
            }
        }
        assert_eq!(
            completed_at,
            Some(21),
            "isolated 32 ms click at frame 16 must not reset trailing silence timer"
        );
    }
}
