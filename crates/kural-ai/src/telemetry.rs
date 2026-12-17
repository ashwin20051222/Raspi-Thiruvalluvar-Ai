use kural_core::{AgeGroup, Language};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};

static TRACE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Per-stage latency telemetry (milliseconds) recorded in `$XDG_DATA_HOME/.../rag_traces.jsonl`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageLatencies {
    pub vad_ms: u32,
    pub stt_ms: u32,
    pub embed_ms: u32,
    pub rrf_ms: u32,
    pub rerank_ms: u32,
    pub guardrail_ms: u32,
    pub governor_ms: u32,
    #[serde(default)]
    pub llm_ttft_ms: u32,
    #[serde(default)]
    pub llm_total_ms: u32,
    #[serde(default)]
    pub first_audio_ms: u32,
    pub total_ms: u32,
}

/// Structured offline RAG query span serialized as one JSON line per query (zero raw mic PCM).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RagTraceSpan {
    pub trace_id: String,
    pub timestamp_utc: String,
    pub age_group: AgeGroup,
    pub ui_lang: Language,
    pub route: String,
    pub redacted_query: String,
    pub stage_latencies_ms: StageLatencies,
    pub cited_kurals: Vec<u16>,
    pub max_vec_cosine: f32,
    pub max_rrf_score: f32,
    pub rerank_top_score: Option<f32>,
    pub out_of_scope: bool,
    pub guardrail_flags: Vec<String>,
    pub governance_adjustments: Vec<String>,
    pub degraded_mode: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stt_text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parsed_kural_id: Option<u16>,
    #[serde(default)]
    pub db_hit: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guardrail_stage: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guardrail_decision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sentence_governor_stats: Option<kural_core::SentenceGovernorStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tts_rtf: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_reason: Option<String>,
}

impl Default for RagTraceSpan {
    fn default() -> Self {
        Self {
            trace_id: String::new(),
            timestamp_utc: String::new(),
            age_group: AgeGroup::Adult,
            ui_lang: Language::Tamil,
            route: String::new(),
            redacted_query: String::new(),
            stage_latencies_ms: StageLatencies::default(),
            cited_kurals: Vec::new(),
            max_vec_cosine: 0.0,
            max_rrf_score: 0.0,
            rerank_top_score: None,
            out_of_scope: false,
            guardrail_flags: Vec::new(),
            governance_adjustments: Vec::new(),
            degraded_mode: false,
            stt_text: None,
            parsed_kural_id: None,
            db_hit: false,
            guardrail_stage: None,
            guardrail_decision: None,
            sentence_governor_stats: None,
            tts_rtf: None,
            error_reason: None,
        }
    }
}

/// Diagnostic metrics produced alongside a `GroundedAnswer` for trace logging & eval parity.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RagQueryDiagnostics {
    pub route: String,
    pub latencies: StageLatencies,
    pub max_vec_cosine: f32,
    pub max_rrf_score: f32,
    pub rerank_top_score: Option<f32>,
    pub stage1_top15_kurals: Vec<u16>,
    pub reranked_kurals: Vec<u16>,
    pub guardrail_flags: Vec<String>,
}

/// Parse a serialized JSONL trace line back into [`RagTraceSpan`] (used by tests & CLI parity).
pub fn parse_trace_span_json(line: &str) -> Result<RagTraceSpan, crate::AiError> {
    serde_json::from_str(line)
        .map_err(|e| crate::AiError::InvalidInput(format!("invalid rag trace json: {e}")))
}

/// Generate a monotonically unique trace ID without external crates.
pub fn next_trace_id() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = TRACE_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("kural-{ms}-{seq}")
}

/// Format current system wall clock as compact ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn current_utc_rfc3339() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_unix_secs_utc(secs)
}

fn format_unix_secs_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;

    // Howard Hinnant's civil-from-days algorithm (UTC proleptic Gregorian).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Redact emails and `>= 7`-digit phone / ID numbers while leaving `1..=1330` Kural digits intact.
pub fn scrub_pii(input: &str) -> String {
    let email_pass = redact_emails(input);
    redact_long_digit_runs(&email_pass)
}

fn redact_emails(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    let mut last_copy = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'@' {
            let mut left = i;
            while left > last_copy && is_email_local_byte(bytes[left - 1]) {
                left -= 1;
            }
            let mut right = i + 1;
            while right < bytes.len() && is_email_domain_byte(bytes[right]) {
                right += 1;
            }
            // Trim trailing sentence dot/hyphen from host part (e.g. "foo@bar.com.").
            while right > i + 1 && matches!(bytes[right - 1], b'.' | b'-') {
                right -= 1;
            }
            let local_ok = i > left;
            let domain = std::str::from_utf8(&bytes[i + 1..right]).unwrap_or("");
            let domain_ok = domain.contains('.')
                && domain.rsplit('.').next().is_some_and(|tld| {
                    tld.len() >= 2 && tld.bytes().all(|b| b.is_ascii_alphabetic())
                });

            if local_ok && domain_ok {
                out.push_str(&input[last_copy..left]);
                out.push_str("[REDACTED_EMAIL]");
                last_copy = right;
                i = right;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&input[last_copy..]);
    out
}

const fn is_email_local_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'%' | b'+' | b'-')
}

const fn is_email_domain_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-')
}

fn redact_long_digit_runs(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut idx = 0usize;

    while idx < chars.len() {
        let (start_byte, ch) = chars[idx];
        let starts_phone = ch.is_ascii_digit()
            || (ch == '+' && idx + 1 < chars.len() && chars[idx + 1].1.is_ascii_digit());
        if !starts_phone {
            out.push(ch);
            idx += 1;
            continue;
        }

        let mut j = idx + 1;
        let mut digit_count = usize::from(ch.is_ascii_digit());
        let mut last_digit_idx = idx;
        let mut has_explicit_phone_punct = ch == '+';
        let mut groups: Vec<usize> = Vec::new();
        let mut cur_group_len = usize::from(ch.is_ascii_digit());

        while j < chars.len() {
            let c = chars[j].1;
            if c.is_ascii_digit() {
                digit_count += 1;
                cur_group_len += 1;
                last_digit_idx = j;
                j += 1;
            } else if matches!(c, ' ' | '-' | '(' | ')') {
                if matches!(c, '-' | '(' | ')') {
                    has_explicit_phone_punct = true;
                }
                if cur_group_len > 0 {
                    groups.push(cur_group_len);
                    cur_group_len = 0;
                }
                if j + 1 < chars.len()
                    && (chars[j + 1].1.is_ascii_digit()
                        || matches!(chars[j + 1].1, '(' | '-' | ' '))
                {
                    j += 1;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        if cur_group_len > 0 {
            groups.push(cur_group_len);
        }

        let end_idx = last_digit_idx + 1;
        let looks_like_phone_or_id = digit_count >= 7
            && (groups.len() <= 1
                || has_explicit_phone_punct
                || (groups.iter().all(|&g| g >= 4) && digit_count >= 10));
        if looks_like_phone_or_id {
            out.push_str("[REDACTED_PHONE]");
            idx = end_idx;
        } else {
            let end_byte = chars.get(end_idx).map_or(input.len(), |(b, _)| *b);
            out.push_str(&input[start_byte..end_byte]);
            idx = end_idx;
        }
    }
    out
}

enum TraceCmd {
    Write(Box<RagTraceSpan>),
    Flush(mpsc::SyncSender<()>),
    Shutdown,
}

/// Non-blocking size-rotated JSONL sink for offline RAG query observability.
#[derive(Clone)]
pub struct TraceSinkHandle {
    tx: Option<mpsc::SyncSender<TraceCmd>>,
    scrub_pii: bool,
    path: Option<PathBuf>,
    thread: Option<std::sync::Arc<std::sync::Mutex<Option<JoinHandle<()>>>>>,
}

impl TraceSinkHandle {
    /// No-op sink when `telemetry.trace_enabled = false`.
    pub fn noop() -> Self {
        Self {
            tx: None,
            scrub_pii: true,
            path: None,
            thread: None,
        }
    }

    /// Spawn a background writer writing rotated JSONL traces up to `max_bytes` per file.
    pub fn spawn(
        path: PathBuf,
        max_bytes: u64,
        max_rotated: u8,
        scrub_pii: bool,
    ) -> Result<Self, crate::AiError> {
        use std::io::{BufWriter, Write};

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                crate::AiError::Inference(format!("create trace dir {}: {e}", parent.display()))
            })?;
        }

        let (tx, rx) = mpsc::sync_channel::<TraceCmd>(256);
        let worker_path = path.clone();
        let join = std::thread::Builder::new()
            .name("kural-trace-sink".to_string())
            .spawn(move || {
                let mut current_size = std::fs::metadata(&worker_path).map(|m| m.len()).unwrap_or(0);
                let open_writer = |p: &Path| -> std::io::Result<BufWriter<std::fs::File>> {
                    let file = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(p)?;
                    Ok(BufWriter::new(file))
                };
                let mut writer_opt = match open_writer(&worker_path) {
                    Ok(w) => Some(w),
                    Err(err) => {
                        tracing::warn!(path = %worker_path.display(), error = %err, "Failed to open RAG trace sink");
                        None
                    }
                };

                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        TraceCmd::Write(span) => {
                            let Ok(line) = serde_json::to_string(&span) else {
                                continue;
                            };
                            let line_bytes = (line.len() + 1) as u64;
                            if max_bytes > 0
                                && current_size > 0
                                && current_size.saturating_add(line_bytes) > max_bytes
                            {
                                if let Some(mut w) = writer_opt.take() {
                                    let _ = w.flush();
                                }
                                rotate_trace_files(&worker_path, max_rotated);
                                current_size = 0;
                                writer_opt = open_writer(&worker_path).ok();
                            }
                            if let Some(w) = writer_opt.as_mut()
                                && w.write_all(line.as_bytes()).is_ok()
                                && w.write_all(b"\n").is_ok()
                            {
                                let _ = w.flush();
                                current_size = current_size.saturating_add(line_bytes);
                            }
                        }
                        TraceCmd::Flush(ack) => {
                            if let Some(w) = writer_opt.as_mut() {
                                let _ = w.flush();
                            }
                            let _ = ack.send(());
                        }
                        TraceCmd::Shutdown => {
                            if let Some(w) = writer_opt.as_mut() {
                                let _ = w.flush();
                            }
                            break;
                        }
                    }
                }
            })
            .map_err(|e| crate::AiError::Inference(format!("spawn trace sink: {e}")))?;

        Ok(Self {
            tx: Some(tx),
            scrub_pii,
            path: Some(path),
            thread: Some(std::sync::Arc::new(std::sync::Mutex::new(Some(join)))),
        })
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn try_record(&self, mut span: RagTraceSpan) {
        if self.scrub_pii {
            span.redacted_query = scrub_pii(&span.redacted_query);
            if let Some(stt) = span.stt_text.take() {
                span.stt_text = Some(scrub_pii(&stt));
            }
        }
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(TraceCmd::Write(Box::new(span)));
        }
    }

    pub fn flush(&self) {
        if let Some(tx) = &self.tx {
            let (ack_tx, ack_rx) = mpsc::sync_channel(1);
            if tx.send(TraceCmd::Flush(ack_tx)).is_ok() {
                let _ = ack_rx.recv();
            }
        }
    }

    pub fn shutdown(&self) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(TraceCmd::Shutdown);
        }
        if let Some(lock) = &self.thread
            && let Ok(mut guard) = lock.lock()
            && let Some(join) = guard.take()
        {
            let _ = join.join();
        }
    }
}

fn rotate_trace_files(base: &Path, max_rotated: u8) {
    if max_rotated == 0 {
        let _ = std::fs::File::create(base);
        return;
    }
    let oldest = PathBuf::from(format!("{}.{}", base.display(), max_rotated));
    if oldest.exists() {
        let _ = std::fs::remove_file(&oldest);
    }
    for idx in (1..max_rotated).rev() {
        let src = PathBuf::from(format!("{}.{}", base.display(), idx));
        let dst = PathBuf::from(format!("{}.{}", base.display(), idx + 1));
        if src.exists() {
            let _ = std::fs::rename(&src, &dst);
        }
    }
    let first = PathBuf::from(format!("{}.1", base.display()));
    if base.exists() {
        let _ = std::fs::rename(base, &first);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn scrub_pii_masks_emails_and_phones_while_preserving_kural_numbers() {
        let s = "Explain Kural 128, 100 200 300, 1000 1234, and 1330; email ashwin.test@example.com or call +91 98765-43210 / 98765 43210 / id 1234 5678 9012.";
        let scrubbed = scrub_pii(s);
        assert!(scrubbed.contains("128"));
        assert!(scrubbed.contains("100 200 300"));
        assert!(scrubbed.contains("1000 1234"));
        assert!(scrubbed.contains("1330"));
        assert!(!scrubbed.contains("ashwin.test@example.com"));
        assert!(!scrubbed.contains("98765-43210"));
        assert!(!scrubbed.contains("98765 43210"));
        assert!(!scrubbed.contains("1234 5678 9012"));
        assert!(scrubbed.contains("[REDACTED_EMAIL]"));
        assert!(scrubbed.contains("[REDACTED_PHONE]"));
    }

    #[test]
    fn trace_sink_writes_jsonl_rotates_files_and_excludes_raw_audio() {
        let dir = TempDir::new().expect("tempdir");
        let trace_path = dir.path().join("rag_traces.jsonl");
        let sink = TraceSinkHandle::spawn(trace_path.clone(), 420, 2, true).expect("spawn sink");

        for i in 1..=6u16 {
            sink.try_record(RagTraceSpan {
                trace_id: next_trace_id(),
                timestamp_utc: current_utc_rfc3339(),
                age_group: AgeGroup::Youth,
                ui_lang: Language::English,
                route: "semantic_rag".into(),
                redacted_query: format!("Kural {i} user@example.com query text padding"),
                stage_latencies_ms: StageLatencies {
                    embed_ms: 1,
                    rrf_ms: 2,
                    total_ms: 5,
                    ..StageLatencies::default()
                },
                cited_kurals: vec![i],
                max_vec_cosine: 0.72,
                max_rrf_score: 0.032,
                rerank_top_score: None,
                out_of_scope: false,
                guardrail_flags: Vec::new(),
                governance_adjustments: Vec::new(),
                degraded_mode: false,
                ..RagTraceSpan::default()
            });
        }
        sink.shutdown();

        assert!(trace_path.is_file(), "primary rag_traces.jsonl missing");
        let rotated_1 = dir.path().join("rag_traces.jsonl.1");
        assert!(rotated_1.is_file(), "expected rotated file .1");
        assert!(!dir.path().join("rag_traces.jsonl.3").exists());

        let content = std::fs::read_to_string(&trace_path).unwrap()
            + "\n"
            + &std::fs::read_to_string(&rotated_1).unwrap();
        assert!(content.contains("[REDACTED_EMAIL]"));
        assert!(!content.contains("user@example.com"));
        assert!(!content.contains("samples_16k"));
        assert!(!content.contains("pcm"));
    }

    #[test]
    fn trace_sink_records_v120_fields_and_scrubs_stt_text() {
        let dir = TempDir::new().expect("tempdir");
        let trace_path = dir.path().join("rag_traces.jsonl");
        let sink =
            TraceSinkHandle::spawn(trace_path.clone(), 16 * 1024, 1, true).expect("spawn sink");

        sink.try_record(RagTraceSpan {
            trace_id: next_trace_id(),
            timestamp_utc: current_utc_rfc3339(),
            age_group: AgeGroup::Adult,
            ui_lang: Language::Tamil,
            route: "local_llm_grounded".into(),
            redacted_query: "Explain Kural 50".into(),
            stage_latencies_ms: StageLatencies {
                rrf_ms: 4,
                rerank_ms: 6,
                guardrail_ms: 1,
                governor_ms: 1,
                llm_ttft_ms: 210,
                llm_total_ms: 840,
                first_audio_ms: 110,
                total_ms: 860,
                ..StageLatencies::default()
            },
            cited_kurals: vec![50],
            stt_text: Some("Call me at +91 9876543210 about Kural 50".into()),
            parsed_kural_id: Some(50),
            db_hit: true,
            guardrail_stage: Some("output".into()),
            guardrail_decision: Some("allow".into()),
            sentence_governor_stats: Some(kural_core::SentenceGovernorStats {
                chunks_emitted: 2,
                sentences_trimmed: 0,
                repeats_dropped: 1,
                acronyms_transliterated: 1,
                aytham_mapped: 1,
            }),
            tts_rtf: Some(0.38),
            error_reason: None,
            ..RagTraceSpan::default()
        });
        sink.shutdown();

        let raw = std::fs::read_to_string(&trace_path).expect("read trace");
        let line = raw.lines().next().expect("trace line");
        let parsed = parse_trace_span_json(line).expect("parse trace json");
        assert!(parsed.db_hit);
        assert_eq!(parsed.parsed_kural_id, Some(50));
        assert_eq!(parsed.guardrail_stage.as_deref(), Some("output"));
        assert_eq!(parsed.guardrail_decision.as_deref(), Some("allow"));
        assert_eq!(parsed.stage_latencies_ms.llm_ttft_ms, 210);
        assert_eq!(parsed.stage_latencies_ms.first_audio_ms, 110);
        assert_eq!(
            parsed
                .sentence_governor_stats
                .as_ref()
                .map(|s| s.chunks_emitted),
            Some(2)
        );
        assert!((parsed.tts_rtf.unwrap_or_default() - 0.38).abs() < 1e-4);
        assert!(!line.contains("9876543210"));
        assert!(
            parsed
                .stt_text
                .as_deref()
                .is_some_and(|s| s.contains("[REDACTED_PHONE]"))
        );
    }
}
