//! Practice-mode sound effects: bundled WAV discovery, defensive RIFF/WAVE parsing, and
//! pure-Rust synthesized fallback cues for when a bundled clip is missing or corrupt.
//!
//! Everything here is panic-free: any I/O or parse failure degrades to a synthesized cue.

#![forbid(unsafe_code)]

use crate::error::AudioError;
use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// Sample rate (`16 kHz` mono) of every synthesized fallback cue.
pub const FALLBACK_CUE_SAMPLE_RATE_HZ: u32 = 16_000;

/// Largest WAV file we are willing to read (practice clips are well under 100 KB).
const MAX_WAV_FILE_BYTES: u64 = 8 * 1024 * 1024;

/// Bounded in-memory cache sizes for zero-delay Practice SFX/cue replays.
const MAX_CACHED_DIR_LISTINGS: usize = 32;
const MAX_CACHED_CLIPS: usize = 32;

#[derive(Default)]
struct PracticeSfxCache {
    variants: HashMap<PathBuf, Vec<PathBuf>>,
    clips: HashMap<PathBuf, (Vec<i16>, u32)>,
}

fn sfx_cache() -> &'static Mutex<PracticeSfxCache> {
    static CACHE: OnceLock<Mutex<PracticeSfxCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(PracticeSfxCache::default()))
}

#[cfg(test)]
pub(crate) fn clear_practice_sfx_cache() {
    if let Ok(mut guard) = sfx_cache().lock() {
        guard.variants.clear();
        guard.clips.clear();
    }
}

/// Which practice cue a caller wants when no bundled file can be loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FallbackCueKind {
    /// Applause-style celebration (soft major chord).
    Clap,
    /// Cheerful rising arpeggio for a correct answer.
    KidsCorrect,
    /// Gentle falling two-note "oops" for a wrong answer (kids).
    KidsOops,
    /// Low, soft, non-harsh tone for a wrong answer (youth / adult).
    Wrong,
    /// Short rising chime used when advancing to the next item.
    ChimeNext,
}

/// Locate the bundled `assets/practice` directory (cached for the process lifetime).
///
/// Order: `KURAL_PRACTICE_ASSETS_DIR`, Android `KURAL_DATA_DIR/assets/practice`, `./assets/practice`,
/// exe-relative `../share/raspi-thiruvalluvar/assets/practice`, `../../assets/practice`, then
/// the system install path.
#[must_use]
pub fn resolve_practice_assets_dir() -> Option<PathBuf> {
    static RESOLVED: OnceLock<Option<PathBuf>> = OnceLock::new();
    RESOLVED
        .get_or_init(resolve_practice_assets_dir_uncached)
        .clone()
}

fn resolve_practice_assets_dir_uncached() -> Option<PathBuf> {
    let env_dir = std::env::var_os("KURAL_PRACTICE_ASSETS_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    #[cfg(target_os = "android")]
    let android_data_dir = std::env::var_os("KURAL_DATA_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    #[cfg(not(target_os = "android"))]
    let android_data_dir: Option<PathBuf> = None;

    let candidates = practice_assets_candidates(
        env_dir.as_deref(),
        android_data_dir.as_deref(),
        std::env::current_exe().ok().as_deref(),
    );
    first_existing_dir(candidates)
}

fn practice_assets_candidates(
    env_dir: Option<&Path>,
    android_data_dir: Option<&Path>,
    exe_path: Option<&Path>,
) -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::with_capacity(8);
    if let Some(dir) = env_dir {
        candidates.push(dir.to_path_buf());
    }
    if let Some(data_dir) = android_data_dir {
        candidates.push(data_dir.join("assets/practice"));
    }
    #[cfg(target_os = "android")]
    {
        for dir in android_practice_asset_candidates() {
            candidates.push(dir);
        }
    }
    candidates.push(PathBuf::from("assets/practice"));
    if let Some(exe) = exe_path
        && let Some(bin_dir) = exe.parent()
    {
        // Portable Windows / Linux zip layout (assets/ beside executable)
        candidates.push(bin_dir.join("assets/practice"));
        // macOS .app bundle layout (Contents/MacOS -> Contents/Resources/assets/practice)
        candidates.push(bin_dir.join("../Resources/assets/practice"));
        // FHS Linux package layout (/usr/bin -> /usr/share/raspi-thiruvalluvar/assets/practice)
        candidates.push(bin_dir.join("../share/raspi-thiruvalluvar/assets/practice"));
    }
    candidates.push(PathBuf::from("../../assets/practice"));
    candidates.push(PathBuf::from(
        "/usr/share/raspi-thiruvalluvar/assets/practice",
    ));
    candidates
}

#[cfg(any(target_os = "android", test))]
fn android_practice_asset_candidates_from(
    home: Option<&Path>,
    xdg_data_home: Option<&Path>,
    tmpdir: Option<&Path>,
    scanned_user_dirs: Vec<PathBuf>,
) -> Vec<PathBuf> {
    let mut out = Vec::with_capacity(8);
    out.push(PathBuf::from(
        "/data/user/0/com.raspi.thiruvalluvar/files/assets/practice",
    ));
    out.push(PathBuf::from(
        "/data/data/com.raspi.thiruvalluvar/files/assets/practice",
    ));
    for dir in scanned_user_dirs {
        out.push(dir.join("assets/practice"));
    }
    if let Some(h) = home
        && h != Path::new("/")
    {
        out.push(h.join("assets/practice"));
    }
    if let Some(xdg) = xdg_data_home {
        out.push(xdg.join("raspi-thiruvalluvar/assets/practice"));
    }
    if let Some(tmp) = tmpdir {
        out.push(tmp.join("raspi-thiruvalluvar/assets/practice"));
    }
    out.push(std::env::temp_dir().join("raspi-thiruvalluvar/assets/practice"));
    out
}

#[cfg(target_os = "android")]
fn android_practice_asset_candidates() -> Vec<PathBuf> {
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let xdg_data_home = std::env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let tmpdir = std::env::var_os("TMPDIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let mut scanned = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/data/user") {
        for entry in entries.flatten() {
            let candidate = entry.path().join("com.raspi.thiruvalluvar/files");
            if candidate.is_dir() {
                scanned.push(candidate);
            }
        }
    }
    android_practice_asset_candidates_from(
        home.as_deref(),
        xdg_data_home.as_deref(),
        tmpdir.as_deref(),
        scanned,
    )
}

fn first_existing_dir(candidates: impl IntoIterator<Item = PathBuf>) -> Option<PathBuf> {
    candidates.into_iter().find(|p| p.is_dir())
}

fn wav_err(msg: &str) -> AudioError {
    AudioError::StreamError(format!("wav: {msg}"))
}

fn le_u16(b: &[u8], at: usize) -> Option<u16> {
    let s = b.get(at..at.checked_add(2)?)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn le_u32(b: &[u8], at: usize) -> Option<u32> {
    let s = b.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Parse an in-memory RIFF/WAVE PCM16 file (mono, stereo, or multichannel, downmixed to mono).
///
/// Unknown chunks are skipped; truncated `data` chunks are clamped to the available bytes.
///
/// # Errors
/// Returns [`AudioError::StreamError`] for anything that is not a well-formed PCM16 WAV.
pub fn parse_pcm16_wav(bytes: &[u8]) -> Result<(Vec<i16>, u32), AudioError> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(wav_err("not a RIFF/WAVE file"));
    }
    let mut pos = 12usize;
    let mut fmt: Option<(u16, u16, u32, u16)> = None; // (tag, channels, rate, bits)
    let mut data: Option<&[u8]> = None;

    while pos.checked_add(8).is_some_and(|end| end <= bytes.len()) {
        let id = &bytes[pos..pos + 4];
        let size =
            le_u32(bytes, pos + 4).ok_or_else(|| wav_err("truncated chunk header"))? as usize;
        let body_start = pos + 8;
        let available = bytes.len() - body_start;
        let body_len = size.min(available);
        let body = &bytes[body_start..body_start + body_len];
        if id == b"fmt " {
            if body.len() < 16 {
                return Err(wav_err("fmt chunk too small"));
            }
            let tag = le_u16(body, 0).ok_or_else(|| wav_err("bad fmt"))?;
            let channels = le_u16(body, 2).ok_or_else(|| wav_err("bad fmt"))?;
            let rate = le_u32(body, 4).ok_or_else(|| wav_err("bad fmt"))?;
            let bits = le_u16(body, 14).ok_or_else(|| wav_err("bad fmt"))?;
            // WAVE_FORMAT_EXTENSIBLE: real tag is the first two bytes of the sub-format GUID.
            let tag = if tag == 0xFFFE && body.len() >= 26 {
                le_u16(body, 24).unwrap_or(tag)
            } else {
                tag
            };
            fmt = Some((tag, channels, rate, bits));
        } else if id == b"data" {
            data = Some(body);
            if fmt.is_some() {
                break;
            }
        }
        // Chunks are word-aligned; an odd size has a pad byte.
        let advance = match size.checked_add(size & 1) {
            Some(a) => a,
            None => break,
        };
        pos = match body_start.checked_add(advance) {
            Some(p) => p,
            None => break,
        };
    }

    let (tag, channels, rate, bits) = fmt.ok_or_else(|| wav_err("missing fmt chunk"))?;
    let data = data.ok_or_else(|| wav_err("missing data chunk"))?;
    if tag != 1 {
        return Err(wav_err("not PCM"));
    }
    if bits != 16 {
        return Err(wav_err("only 16-bit PCM is supported"));
    }
    if channels == 0 || channels > 8 {
        return Err(wav_err("unsupported channel count"));
    }
    if !(8_000..=192_000).contains(&rate) {
        return Err(wav_err("unsupported sample rate"));
    }

    let ch = usize::from(channels);
    let frame_bytes = ch * 2;
    let frames = data.len() / frame_bytes;
    if frames == 0 {
        return Err(wav_err("no audio frames"));
    }
    let mut out = Vec::with_capacity(frames);
    for frame in data.chunks_exact(frame_bytes) {
        let mut acc: i32 = 0;
        for s in frame.chunks_exact(2) {
            acc += i32::from(i16::from_le_bytes([s[0], s[1]]));
        }
        let mixed = acc / i32::from(channels);
        out.push(mixed.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16);
    }
    Ok((out, rate))
}

/// Read a PCM16 WAV file (mono or stereo) as mono samples plus its sample rate.
///
/// # Errors
/// Returns [`AudioError::StreamError`] on I/O failure, oversize files, or malformed WAV data.
pub fn load_pcm16_wav_mono(path: &Path) -> Result<(Vec<i16>, u32), AudioError> {
    let meta = std::fs::metadata(path)
        .map_err(|e| AudioError::StreamError(format!("wav: stat {}: {e}", path.display())))?;
    if !meta.is_file() {
        return Err(wav_err("not a regular file"));
    }
    if meta.len() > MAX_WAV_FILE_BYTES {
        return Err(wav_err("file too large"));
    }
    let bytes = std::fs::read(path)
        .map_err(|e| AudioError::StreamError(format!("wav: read {}: {e}", path.display())))?;
    parse_pcm16_wav(&bytes)
}

fn envelope(i: usize, n: usize, attack: usize, release: usize) -> f32 {
    let a = if attack > 0 && i < attack {
        0.5 - 0.5 * (PI * i as f32 / attack as f32).cos()
    } else {
        1.0
    };
    let tail = n.saturating_sub(i);
    let r = if release > 0 && tail < release {
        0.5 - 0.5 * (PI * tail as f32 / release as f32).cos()
    } else {
        1.0
    };
    a * r
}

/// Add a soft decaying sine note (with a quiet octave overtone) into `buf` starting at `start`.
fn add_note(buf: &mut [f32], start: usize, len: usize, freq: f32, gain: f32, decay: f32) {
    let rate = FALLBACK_CUE_SAMPLE_RATE_HZ as f32;
    let attack = (rate * 0.008) as usize;
    let release = (rate * 0.03) as usize;
    for i in 0..len {
        let Some(slot) = buf.get_mut(start + i) else {
            break;
        };
        let t = i as f32 / rate;
        let env = envelope(i, len, attack, release) * (-decay * t).exp();
        let phase = 2.0 * PI * freq * t;
        *slot += gain * env * (phase.sin() + 0.18 * (2.0 * phase).sin());
    }
}

fn ms(ms: u32) -> usize {
    (FALLBACK_CUE_SAMPLE_RATE_HZ as usize * ms as usize) / 1000
}

fn finish(buf: Vec<f32>) -> Vec<i16> {
    let peak = buf.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = if peak > 0.0 {
        (0.35 / peak).min(1.0)
    } else {
        1.0
    };
    buf.into_iter()
        .map(|v| ((v * scale).clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16)
        .collect()
}

/// Synthesize a soft 16 kHz fallback cue for `kind` (never silent, never clipping).
#[must_use]
pub fn synthesize_fallback_cue(kind: FallbackCueKind) -> (Vec<i16>, u32) {
    type ToneNote = (u32, u32, f32, f32, f32);
    let (total_ms, notes): (u32, &[ToneNote]) = match kind {
        // (start_ms, len_ms, freq, gain, decay)
        FallbackCueKind::Clap => (
            900,
            &[
                (0, 800, 523.25, 0.30, 3.5),
                (0, 800, 659.25, 0.25, 3.5),
                (0, 800, 783.99, 0.22, 3.5),
                (120, 700, 1046.5, 0.12, 4.5),
            ],
        ),
        FallbackCueKind::KidsCorrect => (
            1100,
            &[
                (0, 360, 523.25, 0.30, 4.0),
                (150, 360, 659.25, 0.30, 4.0),
                (300, 360, 783.99, 0.30, 4.0),
                (450, 650, 1046.5, 0.30, 3.0),
            ],
        ),
        FallbackCueKind::KidsOops => (
            650,
            &[(0, 300, 392.0, 0.30, 5.0), (250, 380, 329.63, 0.30, 5.0)],
        ),
        FallbackCueKind::Wrong => (
            700,
            &[(0, 320, 220.0, 0.30, 4.5), (280, 420, 196.0, 0.30, 4.5)],
        ),
        FallbackCueKind::ChimeNext => (
            420,
            &[(0, 200, 659.25, 0.28, 6.0), (140, 280, 880.0, 0.28, 6.0)],
        ),
    };
    let mut buf = vec![0.0f32; ms(total_ms)];
    for &(start_ms, len_ms, freq, gain, decay) in notes {
        add_note(&mut buf, ms(start_ms), ms(len_ms), freq, gain, decay);
    }
    (finish(buf), FALLBACK_CUE_SAMPLE_RATE_HZ)
}

/// `true` when `rel` is a plain relative path with only normal components and no hidden parts.
fn is_safe_relative(rel: &str) -> bool {
    if rel.is_empty() || rel.contains('\\') || rel.contains('\0') {
        return false;
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        return false;
    }
    p.components().all(|c| match c {
        Component::Normal(s) => !s.to_string_lossy().starts_with('.'),
        _ => false,
    })
}

/// All on-disk variants for a candidate: `<stem>.<ext>` plus numbered `<stem>_NN.<ext>` siblings.
///
/// Results are cached in RAM so repeated Practice replays skip `read_dir()` overhead.
fn collect_variants(path: &Path) -> Vec<PathBuf> {
    if let Ok(guard) = sfx_cache().lock()
        && let Some(cached) = guard.variants.get(path)
    {
        return cached.clone();
    }
    let mut out = Vec::new();
    if path.is_file() {
        out.push(path.to_path_buf());
    }
    let (Some(parent), Some(stem), Some(ext)) = (
        path.parent(),
        path.file_stem().and_then(|s| s.to_str()),
        path.extension().and_then(|s| s.to_str()),
    ) else {
        return out;
    };
    let mut numbered: Vec<PathBuf> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(parent) {
        for entry in rd.flatten() {
            let p = entry.path();
            let Some(name_stem) = p.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some(name_ext) = p.extension().and_then(|s| s.to_str()) else {
                continue;
            };
            if !name_ext.eq_ignore_ascii_case(ext) {
                continue;
            }
            let Some(suffix) = name_stem
                .strip_prefix(stem)
                .and_then(|r| r.strip_prefix('_'))
            else {
                continue;
            };
            if !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) && p.is_file() {
                numbered.push(p);
            }
        }
    }
    numbered.sort();
    out.extend(numbered);
    if let Ok(mut guard) = sfx_cache().lock() {
        if guard.variants.len() >= MAX_CACHED_DIR_LISTINGS {
            guard.variants.clear();
        }
        guard.variants.insert(path.to_path_buf(), out.clone());
    }
    out
}

fn load_cached_wav_mono(path: &Path) -> Result<(Vec<i16>, u32), AudioError> {
    if let Ok(guard) = sfx_cache().lock()
        && let Some(cached) = guard.clips.get(path)
    {
        return Ok(cached.clone());
    }
    let clip = load_pcm16_wav_mono(path)?;
    if !clip.0.is_empty()
        && let Ok(mut guard) = sfx_cache().lock()
    {
        if guard.clips.len() >= MAX_CACHED_CLIPS {
            guard.clips.clear();
        }
        guard.clips.insert(path.to_path_buf(), clip.clone());
    }
    Ok(clip)
}

/// Load the first usable practice clip, or synthesize `fallback`. Never panics.
///
/// `rel_candidates` are tried in order, relative to `assets_dir` (or the auto-resolved practice
/// directory when `None`). For each candidate, numbered siblings (`<stem>_01.wav`, ...) join the
/// pool and `cycle_seed % pool_len` chooses the variant, so repeated cycles rotate through them.
/// Corrupt variants are skipped. Decoded clips and directory listings are cached in RAM.
#[must_use]
pub fn load_practice_audio_clip(
    assets_dir: Option<&Path>,
    rel_candidates: &[&str],
    cycle_seed: u64,
    fallback: FallbackCueKind,
) -> (Vec<i16>, u32) {
    let resolved;
    let dir = match assets_dir {
        Some(d) => Some(d),
        None => {
            resolved = resolve_practice_assets_dir();
            resolved.as_deref()
        }
    };
    if let Some(dir) = dir {
        for rel in rel_candidates {
            if !is_safe_relative(rel) {
                continue;
            }
            let variants = collect_variants(&dir.join(rel));
            if variants.is_empty() {
                continue;
            }
            let start = (cycle_seed % variants.len() as u64) as usize;
            for k in 0..variants.len() {
                let path = &variants[(start + k) % variants.len()];
                if let Ok(clip) = load_cached_wav_mono(path)
                    && !clip.0.is_empty()
                {
                    return clip;
                }
            }
        }
    }
    synthesize_fallback_cue(fallback)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    static COUNTER: AtomicU32 = AtomicU32::new(0);

    struct TmpDir(PathBuf);
    impl TmpDir {
        fn new() -> Self {
            let n = COUNTER.fetch_add(1, Ordering::SeqCst);
            let p =
                std::env::temp_dir().join(format!("kural_practice_sfx_{}_{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).expect("mkdir");
            Self(p)
        }
    }
    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_wav(channels: u16, rate: u32, samples: &[i16], extra_chunk: bool) -> Vec<u8> {
        let mut data = Vec::new();
        for s in samples {
            data.extend_from_slice(&s.to_le_bytes());
        }
        let mut body = Vec::new();
        body.extend_from_slice(b"WAVE");
        if extra_chunk {
            body.extend_from_slice(b"LIST");
            body.extend_from_slice(&3u32.to_le_bytes());
            body.extend_from_slice(&[1, 2, 3, 0]); // 3 bytes + pad
        }
        body.extend_from_slice(b"fmt ");
        body.extend_from_slice(&16u32.to_le_bytes());
        body.extend_from_slice(&1u16.to_le_bytes());
        body.extend_from_slice(&channels.to_le_bytes());
        body.extend_from_slice(&rate.to_le_bytes());
        body.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
        body.extend_from_slice(&(channels * 2).to_le_bytes());
        body.extend_from_slice(&16u16.to_le_bytes());
        body.extend_from_slice(b"data");
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(&data);
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn parses_mono_and_skips_unknown_chunks() {
        let wav = make_wav(1, 22_050, &[1, -2, 300, -400], true);
        let (pcm, rate) = parse_pcm16_wav(&wav).expect("parse");
        assert_eq!(rate, 22_050);
        assert_eq!(pcm, vec![1, -2, 300, -400]);
    }

    #[test]
    fn downmixes_stereo_to_mono() {
        let wav = make_wav(
            2,
            44_100,
            &[100, 300, -200, -400, i16::MAX, i16::MAX],
            false,
        );
        let (pcm, rate) = parse_pcm16_wav(&wav).expect("parse");
        assert_eq!(rate, 44_100);
        assert_eq!(pcm, vec![200, -300, i16::MAX]);
    }

    #[test]
    fn corrupt_inputs_error_without_panic() {
        assert!(parse_pcm16_wav(&[]).is_err());
        assert!(parse_pcm16_wav(b"RIFF").is_err());
        assert!(parse_pcm16_wav(b"RIFF\0\0\0\0WAVE").is_err());
        assert!(parse_pcm16_wav(b"not a wav file at all, definitely").is_err());
        let good = make_wav(1, 22_050, &[1, 2, 3, 4], false);
        for cut in 0..good.len() {
            let _ = parse_pcm16_wav(&good[..cut]); // must never panic
        }
        // Huge declared chunk size must not overflow or panic.
        let mut huge = good.clone();
        huge[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        let _ = parse_pcm16_wav(&huge);
        // Non-PCM / wrong bit depth rejected.
        let mut float_tag = good.clone();
        float_tag[20] = 3;
        assert!(parse_pcm16_wav(&float_tag).is_err());
        let mut bits8 = good;
        bits8[34] = 8;
        assert!(parse_pcm16_wav(&bits8).is_err());
    }

    #[test]
    fn truncated_data_chunk_is_clamped() {
        let mut wav = make_wav(1, 22_050, &[5, 6, 7, 8], false);
        wav.truncate(wav.len() - 3); // drops sample 7 and half of 8 (5 bytes remain)
        let (pcm, _) = parse_pcm16_wav(&wav).expect("parse");
        assert_eq!(pcm, vec![5, 6]);
    }

    #[test]
    fn synthesized_cues_are_audible_and_not_clipping() {
        for kind in [
            FallbackCueKind::Clap,
            FallbackCueKind::KidsCorrect,
            FallbackCueKind::KidsOops,
            FallbackCueKind::Wrong,
            FallbackCueKind::ChimeNext,
        ] {
            let (pcm, rate) = synthesize_fallback_cue(kind);
            assert_eq!(rate, FALLBACK_CUE_SAMPLE_RATE_HZ);
            assert!(pcm.len() > 3_000, "{kind:?} too short");
            let peak = pcm.iter().map(|s| i32::from(*s).abs()).max().unwrap_or(0);
            assert!(peak > 4_000, "{kind:?} too quiet: {peak}");
            assert!(peak < 16_000, "{kind:?} too loud: {peak}");
        }
    }

    #[test]
    fn safe_relative_rejects_traversal() {
        assert!(is_safe_relative("audio/sfx/clap.wav"));
        assert!(!is_safe_relative("../x.wav"));
        assert!(!is_safe_relative("audio/../../x.wav"));
        assert!(!is_safe_relative("/etc/passwd"));
        assert!(!is_safe_relative("audio\\sfx.wav"));
        assert!(!is_safe_relative(".hidden/x.wav"));
        assert!(!is_safe_relative(""));
    }

    #[test]
    fn missing_dir_or_file_uses_fallback() {
        let tmp = TmpDir::new();
        let (a, ra) =
            load_practice_audio_clip(Some(&tmp.0), &["nope.wav"], 0, FallbackCueKind::ChimeNext);
        let (b, rb) = synthesize_fallback_cue(FallbackCueKind::ChimeNext);
        assert_eq!((a, ra), (b, rb));
        let (c, _) = load_practice_audio_clip(
            Some(Path::new("/definitely/not/here")),
            &["x.wav"],
            3,
            FallbackCueKind::Wrong,
        );
        assert!(!c.is_empty());
    }

    #[test]
    fn corrupt_file_falls_back_and_traversal_is_ignored() {
        let tmp = TmpDir::new();
        std::fs::write(tmp.0.join("bad.wav"), b"garbage").expect("write");
        let (clip, rate) = load_practice_audio_clip(
            Some(&tmp.0),
            &["bad.wav", "../bad.wav"],
            0,
            FallbackCueKind::KidsOops,
        );
        assert_eq!(rate, FALLBACK_CUE_SAMPLE_RATE_HZ);
        assert_eq!(clip, synthesize_fallback_cue(FallbackCueKind::KidsOops).0);
    }

    #[test]
    fn numbered_variants_rotate_with_cycle_seed() {
        let tmp = TmpDir::new();
        std::fs::write(
            tmp.0.join("clap_01.wav"),
            make_wav(1, 22_050, &[11; 8], false),
        )
        .expect("write");
        std::fs::write(
            tmp.0.join("clap_02.wav"),
            make_wav(1, 22_050, &[22; 8], false),
        )
        .expect("write");
        std::fs::write(
            tmp.0.join("clap_x.wav"),
            make_wav(1, 22_050, &[99; 8], false),
        )
        .expect("write");
        let pick = |seed| {
            load_practice_audio_clip(Some(&tmp.0), &["clap.wav"], seed, FallbackCueKind::Clap).0[0]
        };
        assert_eq!(pick(0), 11);
        assert_eq!(pick(1), 22);
        assert_eq!(pick(2), 11);
        assert_eq!(pick(u64::MAX), 22);
        // With a base file the pool is [clap.wav, _01, _02].
        std::fs::write(tmp.0.join("clap.wav"), make_wav(1, 22_050, &[7; 8], false)).expect("write");
        clear_practice_sfx_cache();
        assert_eq!(pick(0), 7);
        assert_eq!(pick(1), 11);
        assert_eq!(pick(2), 22);
    }

    #[test]
    fn replay_serves_decoded_pcm_from_ram_cache_without_disk_read() {
        let tmp = TmpDir::new();
        let wav_path = tmp.0.join("cached_cue.wav");
        std::fs::write(&wav_path, make_wav(1, 22_050, &[123, -456, 789], false)).expect("write");
        let (first, sr1) =
            load_practice_audio_clip(Some(&tmp.0), &["cached_cue.wav"], 0, FallbackCueKind::Clap);
        assert_eq!((first.as_slice(), sr1), (&[123, -456, 789][..], 22_050));
        // Remove the file from disk — replay must hit the in-memory cache immediately.
        std::fs::remove_file(&wav_path).expect("remove");
        let (replayed, sr2) =
            load_practice_audio_clip(Some(&tmp.0), &["cached_cue.wav"], 0, FallbackCueKind::Clap);
        assert_eq!((replayed, sr2), (first, sr1));
    }

    #[test]
    fn corrupt_variant_is_skipped_for_good_one() {
        let tmp = TmpDir::new();
        std::fs::write(tmp.0.join("clap_01.wav"), b"junk").expect("write");
        std::fs::write(
            tmp.0.join("clap_02.wav"),
            make_wav(1, 22_050, &[5; 8], false),
        )
        .expect("write");
        let (clip, rate) =
            load_practice_audio_clip(Some(&tmp.0), &["clap.wav"], 0, FallbackCueKind::Clap);
        assert_eq!((clip[0], rate), (5, 22_050));
    }

    #[test]
    fn first_existing_dir_picks_first_directory() {
        let tmp = TmpDir::new();
        let got = first_existing_dir(vec![tmp.0.join("missing"), tmp.0.clone()]);
        assert_eq!(got, Some(tmp.0.clone()));
        assert_eq!(first_existing_dir(vec![tmp.0.join("missing")]), None);
    }

    #[test]
    fn resolve_practice_assets_dir_candidates_and_cache_are_consistent() {
        let env_dir = Path::new("/tmp/env_practice_assets");
        let android_dir = Path::new("/data/user/0/app/files");
        let exe_path = Path::new("/opt/app/bin/raspi-thiruvalluvar");
        let cands = practice_assets_candidates(Some(env_dir), Some(android_dir), Some(exe_path));
        assert_eq!(cands[0], env_dir);
        assert_eq!(cands[1], android_dir.join("assets/practice"));
        assert!(cands.iter().any(|p| p == Path::new("assets/practice")));
        assert!(
            cands
                .iter()
                .any(|p| p == Path::new("/usr/share/raspi-thiruvalluvar/assets/practice"))
        );

        let first = resolve_practice_assets_dir();
        let second = resolve_practice_assets_dir();
        assert_eq!(first, second);
    }

    #[test]
    fn android_practice_asset_candidates_include_secondary_user_and_fallbacks() {
        let cands = android_practice_asset_candidates_from(
            Some(Path::new("/data/user/10/com.raspi.thiruvalluvar/files")),
            Some(Path::new("/tmp/xdg")),
            Some(Path::new("/data/local/tmp")),
            vec![PathBuf::from("/data/user/11/com.raspi.thiruvalluvar/files")],
        );
        assert!(
            cands
                .iter()
                .any(|p| p
                    == Path::new("/data/user/0/com.raspi.thiruvalluvar/files/assets/practice"))
        );
        assert!(
            cands
                .iter()
                .any(|p| p
                    == Path::new("/data/user/10/com.raspi.thiruvalluvar/files/assets/practice"))
        );
        assert!(
            cands
                .iter()
                .any(|p| p
                    == Path::new("/data/user/11/com.raspi.thiruvalluvar/files/assets/practice"))
        );
        assert!(
            cands
                .iter()
                .any(|p| p == Path::new("/tmp/xdg/raspi-thiruvalluvar/assets/practice"))
        );
        assert!(
            cands
                .iter()
                .any(|p| p == Path::new("/data/local/tmp/raspi-thiruvalluvar/assets/practice"))
        );
        // Root "/" HOME must never be treated as an app storage dir.
        let root_cands =
            android_practice_asset_candidates_from(Some(Path::new("/")), None, None, Vec::new());
        assert!(
            !root_cands
                .iter()
                .any(|p| p == Path::new("/assets/practice"))
        );
    }

    #[test]
    fn bundled_practice_assets_load_when_present() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/practice");
        if !dir.is_dir() {
            return;
        }
        for rel in [
            "audio/sfx/clap.wav",
            "audio/feedback/en/kids_correct.wav",
            "audio/feedback/en/kids_oops.wav",
            "audio/feedback/ta/youth_wrong.wav",
            "audio/feedback/ta/adult_wrong.wav",
        ] {
            let (pcm, rate) = load_pcm16_wav_mono(&dir.join(rel)).expect(rel);
            assert_eq!(rate, 22_050, "{rel}");
            assert!(pcm.len() > 10_000, "{rel}");
        }
    }
}
