//! Pure-Rust local LLM supervisor (`llama-server`) and OpenAI-compatible SSE streaming client.
//!
//! Designed strictly for 100% offline loopback inference (`127.0.0.1` / `localhost`) with
//! zero Ollama dependency and zero `unsafe` code.

use crate::AiError;
use kural_core::{AgeGroup, AiConfig, Language};
use serde_json::{Value as JsonValue, json};
use std::fs;
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const CLAUSE_SPLIT_MIN_CHARS: usize = 60;
const CLAUSE_SPLIT_MIN_WORDS: usize = 6;
const TCP_PROBE_TIMEOUT_MS: u64 = 120;

/// Request parameters for a streamed bilingual local LLM response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmRequest {
    pub query: String,
    pub lang: Language,
    pub age: AgeGroup,
    pub seed_kural: Option<u16>,
}

/// Measured streaming latency and throughput metrics from a local LLM turn.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LlmStreamMetrics {
    pub ttft_ms: u64,
    pub first_sentence_ms: u64,
    pub total_ms: u64,
    pub tokens_generated: u32,
    pub tokens_per_sec: f32,
}

/// Complete streamed LLM answer alongside timing telemetry.
#[derive(Debug, Clone, PartialEq)]
pub struct LlmAnswer {
    pub text: String,
    pub metrics: LlmStreamMetrics,
}

/// Discover the `llama-server` executable bundled with `raspi-thiruvalluvar` or on `$PATH`.
#[must_use]
pub fn discover_llama_server_bin(models_dir: &Path, ai_cfg: &AiConfig) -> Option<PathBuf> {
    if let Some(explicit) = ai_cfg.llm_server_bin.as_deref() {
        if is_executable_file(explicit) {
            return Some(explicit.to_path_buf());
        }
        if explicit.components().count() == 1
            && let Some(found) = find_on_path(explicit)
        {
            return Some(found);
        }
    }

    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("llama-server"));
    }
    candidates.push(models_dir.join("llm").join("llama-server"));
    candidates.push(
        models_dir
            .join("bin")
            .join(std::env::consts::ARCH)
            .join("llama-server"),
    );
    if std::env::consts::ARCH == "aarch64" {
        candidates.push(models_dir.join("bin").join("arm64").join("llama-server"));
    }
    if let Some(share_root) = models_dir.parent() {
        candidates.push(share_root.join("bin").join("llama-server"));
    }
    candidates.push(PathBuf::from(
        "/usr/share/raspi-thiruvalluvar/bin/llama-server",
    ));
    candidates.push(PathBuf::from("/opt/raspi-thiruvalluvar/bin/llama-server"));

    for candidate in candidates {
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }

    find_on_path(Path::new("llama-server"))
}

/// Discover the quantized `.gguf` model file, prioritizing `Qwen3.5-2B-Q4_K_M` and falling back
/// to `Qwen3-1.7B` before any other `.gguf` file.
#[must_use]
pub fn discover_llm_gguf_model(models_dir: &Path, ai_cfg: &AiConfig) -> Option<PathBuf> {
    if let Some(explicit) = ai_cfg.llm_model_path.as_deref()
        && explicit.is_file()
    {
        return Some(explicit.to_path_buf());
    }

    let search_dirs = [
        models_dir.join("llm"),
        models_dir.to_path_buf(),
        PathBuf::from("/usr/share/raspi-thiruvalluvar/models/llm"),
        PathBuf::from("/opt/raspi-thiruvalluvar/models/llm"),
    ];

    let mut ranked: Vec<(u32, String, PathBuf)> = Vec::new();
    for dir in &search_dirs {
        if !dir.is_dir() {
            continue;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            if !ext.eq_ignore_ascii_case("gguf") {
                continue;
            }
            let fname = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            // Skip multimodal vision projector files.
            if fname.contains("mmproj") {
                continue;
            }
            let score = score_gguf_filename(&fname);
            ranked.push((score, fname, path));
        }
    }

    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked.into_iter().map(|(_, _, p)| p).next()
}

fn score_gguf_filename(lower_name: &str) -> u32 {
    let is_qwen35_2b = lower_name.contains("qwen3.5") && lower_name.contains("2b");
    let is_qwen3_17b = lower_name.contains("qwen3") && lower_name.contains("1.7b");
    let is_q4km = lower_name.contains("q4_k_m");

    if is_qwen35_2b && is_q4km {
        100
    } else if is_qwen35_2b {
        90
    } else if is_qwen3_17b && is_q4km {
        75
    } else if is_qwen3_17b {
        65
    } else if lower_name.contains("qwen2.5") {
        10
    } else if is_q4km {
        40
    } else {
        30
    }
}

fn find_on_path(bin_name: &Path) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin_name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path)
            .map(|m| (m.permissions().mode() & 0o111) != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn parse_loopback_host_port(endpoint: &str) -> Option<(String, u16)> {
    let url = reqwest::Url::parse(endpoint).ok()?;
    if url.scheme() != "http" {
        return None;
    }
    let host = url.host_str()?;
    let normalized_host = match host {
        "127.0.0.1" | "localhost" | "[::1]" | "::1" => {
            if host == "localhost" {
                "127.0.0.1".to_string()
            } else if host == "::1" || host == "[::1]" {
                "::1".to_string()
            } else {
                host.to_string()
            }
        }
        _ => return None,
    };
    let port = url.port_or_known_default()?;
    Some((normalized_host, port))
}

fn probe_loopback_listening(host: &str, port: u16) -> bool {
    let addr_str = if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    let Ok(addr) = addr_str.parse::<SocketAddr>() else {
        return false;
    };
    TcpStream::connect_timeout(&addr, Duration::from_millis(TCP_PROBE_TIMEOUT_MS)).is_ok()
}

/// Process guard owning an auto-spawned bundled `llama-server` subprocess.
///
/// Terminates the child server cleanly on [`Self::shutdown`] or [`Drop`].
pub struct LlamaServerGuard {
    child: Option<Child>,
    endpoint: String,
    server_bin: PathBuf,
    model_path: PathBuf,
}

impl LlamaServerGuard {
    /// Auto-spawn bundled `llama-server` on loopback if `ai_cfg.llm_auto_spawn` is `true`,
    /// no local listener is already active, and both `llama-server` and `.gguf` model exist.
    pub fn start_if_configured(models_dir: &Path, ai_cfg: &AiConfig) -> Option<Self> {
        if !ai_cfg.llm_auto_spawn {
            return None;
        }
        let Some((host, port)) = parse_loopback_host_port(&ai_cfg.llm_endpoint) else {
            tracing::warn!(
                endpoint = %ai_cfg.llm_endpoint,
                "Refusing to auto-spawn llama-server for non-loopback or non-HTTP endpoint"
            );
            return None;
        };
        if probe_loopback_listening(&host, port) {
            tracing::info!(
                %host,
                port,
                "Local LLM server already listening on loopback; reusing existing endpoint"
            );
            return None;
        }
        let Some(server_bin) = discover_llama_server_bin(models_dir, ai_cfg) else {
            tracing::info!(
                models_dir = %models_dir.display(),
                "Bundled llama-server binary not found; Q&A will report offline notice until installed"
            );
            return None;
        };
        let Some(model_path) = discover_llm_gguf_model(models_dir, ai_cfg) else {
            tracing::info!(
                models_dir = %models_dir.display(),
                "Local GGUF model not found; Q&A will report offline notice until installed"
            );
            return None;
        };

        let mut cmd = build_llama_server_command(&server_bin, &model_path, &host, port, ai_cfg);

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                tracing::warn!(
                    bin = %server_bin.display(),
                    model = %model_path.display(),
                    error = %err,
                    "Failed to spawn bundled llama-server"
                );
                return None;
            }
        };

        // Quick non-blocking sanity check in case dynamic library loading failed immediately.
        std::thread::sleep(Duration::from_millis(25));
        if let Ok(Some(status)) = child.try_wait() {
            tracing::warn!(
                bin = %server_bin.display(),
                %status,
                "Bundled llama-server exited immediately after launch"
            );
            return None;
        }

        tracing::info!(
            pid = child.id(),
            bin = %server_bin.display(),
            model = %model_path.display(),
            threads = ai_cfg.llm_threads,
            ctx_size = ai_cfg.llm_ctx_size,
            port,
            "Spawned bundled offline llama-server"
        );

        Some(Self {
            child: Some(child),
            endpoint: ai_cfg.llm_endpoint.clone(),
            server_bin,
            model_path,
        })
    }

    /// Configured endpoint URL served by this guarded process.
    #[must_use]
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Path to the active `llama-server` executable.
    #[must_use]
    pub fn server_bin(&self) -> &Path {
        &self.server_bin
    }

    /// Path to the loaded GGUF model file.
    #[must_use]
    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    /// Terminate the supervised `llama-server` child cleanly.
    pub fn shutdown(&mut self) {
        if let Some(mut child) = self.child.take() {
            let pid = child.id();
            let _ = child.kill();
            let _ = child.wait();
            tracing::info!(pid, "Stopped bundled llama-server");
        }
    }
}

impl Drop for LlamaServerGuard {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Construct the supervised `llama-server` spawn command with explicit loopback binding and
/// bundled shared-library search path so sibling `.so` files resolve without `ldconfig`.
#[must_use]
pub fn build_llama_server_command(
    server_bin: &Path,
    model_path: &Path,
    host: &str,
    port: u16,
    ai_cfg: &AiConfig,
) -> Command {
    let mut cmd = Command::new(server_bin);
    cmd.args([
        "--host",
        host,
        "--port",
        &port.to_string(),
        "-m",
        &model_path.to_string_lossy(),
        "--threads",
        &ai_cfg.llm_threads.max(1).to_string(),
        "--ctx-size",
        &ai_cfg.llm_ctx_size.to_string(),
        "--reasoning",
        "off",
        "--reasoning-budget",
        "0",
        "--no-webui",
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());

    if let Some(bin_dir) = server_bin.parent().filter(|p| !p.as_os_str().is_empty()) {
        let mut paths = vec![bin_dir.to_path_buf()];
        if let Some(existing) = std::env::var_os("LD_LIBRARY_PATH") {
            paths.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            cmd.env("LD_LIBRARY_PATH", joined);
        }
    }
    cmd
}

/// Build a compact (< 90 tokens) bilingual, age-tier-aware Thiruvalluvar system prompt.
#[must_use]
pub fn build_system_prompt(lang: Language, age: AgeGroup, seed_kural: Option<u16>) -> String {
    match lang {
        Language::Tamil => {
            let audience = match age {
                AgeGroup::Kids => "சிறுவருக்கு எளிய, இனிய கதை நடையில்",
                AgeGroup::Youth => "மாணவர் மற்றும் இளைஞருக்கு நடைமுறை வாழ்க்கை உதாரணத்துடன்",
                AgeGroup::Adult => "பெரியோருக்கும் அறிஞருக்கும் ஆழமான திருக்குறள் பொருளுடன்",
            };
            let focus = seed_kural
                .map(|n| format!("குறள் {n} குறித்து "))
                .unwrap_or_default();
            format!(
                "நீங்கள் திருவள்ளுவர் AI. {focus}{audience} 2 முதல் 4 தெளிவான தமிழ் வாக்கியங்களில் பதில் கூறுங்கள். புள்ளிகள், நட்சத்திரங்கள், ஈமோஜி தவிர்த்து இயல்பான பேச்சு நடையில் எழுதுங்கள்."
            )
        }
        Language::English => {
            let audience = match age {
                AgeGroup::Kids => "a child using simple, warm storytelling",
                AgeGroup::Youth => "a student or young adult with practical clarity",
                AgeGroup::Adult => "an adult reader with philosophical depth",
            };
            let focus = seed_kural
                .map(|n| format!("Focus on Kural {n} when relevant. "))
                .unwrap_or_default();
            format!(
                "You are Thiruvalluvar AI. {focus}Answer in 2 to 4 concise, natural English sentences tailored for {audience}. Use plain spoken prose without markdown, lists, or emojis."
            )
        }
    }
}

/// Construct the OpenAI-compatible `/v1/chat/completions` streaming request JSON with thinking disabled.
#[must_use]
pub fn build_chat_completion_payload(req: &LlmRequest, ai_cfg: &AiConfig) -> JsonValue {
    let sys_prompt = build_system_prompt(req.lang, req.age, req.seed_kural);
    json!({
        "model": ai_cfg.llm_model_name,
        "stream": true,
        "temperature": ai_cfg.llm_temperature,
        "max_tokens": ai_cfg.llm_max_tokens,
        "enable_thinking": false,
        "reasoning_format": "none",
        "chat_template_kwargs": {
            "enable_thinking": false
        },
        "messages": [
            { "role": "system", "content": sys_prompt },
            { "role": "user", "content": req.query.trim() }
        ]
    })
}

fn find_ascii_ci(haystack: &str, needle_lower: &str) -> Option<usize> {
    if needle_lower.is_empty() || haystack.len() < needle_lower.len() {
        return None;
    }
    let hb = haystack.as_bytes();
    let nb = needle_lower.as_bytes();
    hb.windows(nb.len())
        .position(|w| w.eq_ignore_ascii_case(nb))
}

fn trailing_tag_prefix_len(s: &str, open_tag_lower: &str) -> usize {
    let bytes = s.as_bytes();
    let tag_bytes = open_tag_lower.as_bytes();
    let max_check = (tag_bytes.len().saturating_sub(1)).min(bytes.len());
    for len in (1..=max_check).rev() {
        let start = bytes.len() - len;
        if s.is_char_boundary(start) && bytes[start..].eq_ignore_ascii_case(&tag_bytes[..len]) {
            return len;
        }
    }
    0
}

/// Incremental `<think>...</think>` filter safe across arbitrary token splits and UTF-8 text.
#[derive(Debug, Default)]
pub struct ThinkTagStripper {
    pending: String,
    in_think: bool,
}

impl ThinkTagStripper {
    /// Create a new `<think>...</think>` stripper.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Push a streamed text delta and return sanitized visible output.
    pub fn push(&mut self, delta: &str) -> String {
        if !delta.is_empty() {
            self.pending.push_str(delta);
        }
        let mut out = String::new();
        loop {
            if self.in_think {
                if let Some(end_idx) = find_ascii_ci(&self.pending, "</think>") {
                    self.pending.drain(..end_idx + "</think>".len());
                    self.in_think = false;
                    continue;
                }
                // Keep enough trailing bytes to detect a split `</think>` closing tag.
                let keep = trailing_tag_prefix_len(&self.pending, "</think>");
                let drop_len = self.pending.len().saturating_sub(keep);
                if drop_len > 0 && self.pending.is_char_boundary(drop_len) {
                    self.pending.drain(..drop_len);
                } else if drop_len > 0 {
                    let mut safe = drop_len;
                    while safe > 0 && !self.pending.is_char_boundary(safe) {
                        safe -= 1;
                    }
                    self.pending.drain(..safe);
                }
                break;
            } else if let Some(start_idx) = find_ascii_ci(&self.pending, "<think>") {
                out.push_str(&self.pending[..start_idx]);
                self.pending.drain(..start_idx + "<think>".len());
                self.in_think = true;
            } else {
                let hold = trailing_tag_prefix_len(&self.pending, "<think>");
                let emit_end = self.pending.len().saturating_sub(hold);
                if emit_end > 0 {
                    out.push_str(&self.pending[..emit_end]);
                    self.pending.drain(..emit_end);
                }
                break;
            }
        }
        out
    }

    /// Flush any remaining buffered visible output at end-of-stream.
    pub fn flush(&mut self) -> String {
        if self.in_think {
            self.pending.clear();
            self.in_think = false;
            String::new()
        } else {
            std::mem::take(&mut self.pending)
        }
    }
}

/// Buffers streamed LLM tokens and emits complete spoken sentences/clauses immediately for TTS.
#[derive(Debug, Default)]
pub struct LlmSentenceChunker {
    buf: String,
}

impl LlmSentenceChunker {
    /// Create a new incremental sentence/clause chunker.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Append newly revealed LLM text and emit any ready sentences or long comma-clauses.
    pub fn push(&mut self, text: &str) -> Vec<String> {
        if !text.is_empty() {
            self.buf.push_str(text);
        }
        let mut ready = Vec::new();
        while let Some(split_byte_end) = self.next_split_point() {
            let segment: String = self.buf[..split_byte_end].trim().to_string();
            self.buf.drain(..split_byte_end);
            if segment.chars().any(char::is_alphanumeric) {
                ready.push(segment);
            }
        }
        ready
    }

    /// Emit any trailing non-empty clause at end-of-stream.
    pub fn flush(&mut self) -> Option<String> {
        let trimmed = self.buf.trim().to_string();
        self.buf.clear();
        if trimmed.chars().any(char::is_alphanumeric) {
            Some(trimmed)
        } else {
            None
        }
    }

    fn next_split_point(&self) -> Option<usize> {
        let chars: Vec<(usize, char)> = self.buf.char_indices().collect();
        for i in 0..chars.len() {
            let (byte_idx, ch) = chars[i];
            let next_byte = byte_idx + ch.len_utf8();
            if ch == '\n' {
                return Some(next_byte);
            }
            if matches!(ch, '?' | '!' | '।' | '.') {
                let prev_digit = i > 0 && chars[i - 1].1.is_ascii_digit();
                let next_ch = chars.get(i + 1).map(|&(_, c)| c);
                let next_digit = next_ch.is_some_and(|c| c.is_ascii_digit());
                if ch == '.' && prev_digit && next_digit {
                    continue;
                }
                // Wait for a following whitespace or newline after `.` so abbreviations like `மு.வ.`
                // or `Dr.` and decimals like `1.25` stay intact while streaming.
                if let Some(nc) = next_ch {
                    if nc.is_whitespace() || matches!(nc, '"' | '”' | '\'' | ')') {
                        return Some(next_byte);
                    }
                    continue;
                }
                // End of current buffer: emit `?`/`!`/`।` immediately; wait 1 token after `.` in case
                // more decimal digits or initial letters follow.
                if ch != '.' {
                    return Some(next_byte);
                }
            }
            if matches!(ch, ',' | ';' | ':')
                && let Some((_, nc)) = chars.get(i + 1)
                && nc.is_whitespace()
            {
                let prefix = &self.buf[..next_byte];
                let char_count = prefix.chars().count();
                let word_count = prefix.split_whitespace().count();
                if char_count >= CLAUSE_SPLIT_MIN_CHARS && word_count >= CLAUSE_SPLIT_MIN_WORDS {
                    return Some(next_byte);
                }
            }
        }
        None
    }
}

/// Pure-Rust OpenAI SSE streaming client talking to a local loopback `llama-server`.
#[derive(Clone)]
pub struct LocalLlmClient {
    http: reqwest::Client,
    ai_cfg: AiConfig,
}

impl LocalLlmClient {
    /// Construct a new offline loopback streaming client using proxy-free `reqwest`.
    pub fn new(ai_cfg: AiConfig) -> Self {
        let http = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(3))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { http, ai_cfg }
    }

    /// Return the configured loopback completion endpoint URL.
    #[must_use]
    pub fn endpoint(&self) -> &str {
        &self.ai_cfg.llm_endpoint
    }

    /// Stream an OpenAI SSE chat completion, forwarding ready sentences into `sentence_tx` in
    /// parallel with generation and returning the complete response + latency telemetry.
    pub async fn stream_answer(
        &self,
        req: &LlmRequest,
        cancel: &CancellationToken,
        sentence_tx: Option<mpsc::Sender<String>>,
    ) -> Result<LlmAnswer, AiError> {
        if cancel.is_cancelled() {
            return Err(AiError::Cancelled);
        }
        if req.query.trim().is_empty() {
            return Err(AiError::InvalidInput("empty LLM query".to_string()));
        }

        let payload = build_chat_completion_payload(req, &self.ai_cfg);
        let t0 = Instant::now();
        let total_budget = Duration::from_millis(self.ai_cfg.llm_timeout_ms.max(1));
        let first_tok_budget = Duration::from_millis(self.ai_cfg.llm_first_token_timeout_ms.max(1));

        let send_fut = self
            .http
            .post(&self.ai_cfg.llm_endpoint)
            .json(&payload)
            .send();

        let resp = tokio::select! {
            _ = cancel.cancelled() => return Err(AiError::Cancelled),
            res = tokio::time::timeout(first_tok_budget, send_fut) => {
                match res {
                    Ok(Ok(r)) => r,
                    Ok(Err(err)) => {
                        return Err(AiError::Inference(format!(
                            "local LLM endpoint '{}' unreachable: {err}",
                            self.ai_cfg.llm_endpoint
                        )));
                    }
                    Err(_) => {
                        return Err(AiError::Timeout {
                            operation: "llm_connect",
                            timeout_ms: self.ai_cfg.llm_first_token_timeout_ms,
                        });
                    }
                }
            }
        };

        if !resp.status().is_success() {
            return Err(AiError::Inference(format!(
                "local LLM returned HTTP {}",
                resp.status()
            )));
        }

        let mut resp = resp;
        let mut line_bytes: Vec<u8> = Vec::with_capacity(1024);
        let mut full_text = String::new();
        let mut stripper = ThinkTagStripper::new();
        let mut chunker = LlmSentenceChunker::new();
        let mut ttft_ms: Option<u64> = None;
        let mut first_sentence_ms: Option<u64> = None;
        let mut chunk_token_count: u32 = 0;
        let mut usage_tokens: Option<u32> = None;
        let mut saw_done = false;

        while !saw_done {
            if cancel.is_cancelled() {
                return Err(AiError::Cancelled);
            }
            let elapsed = t0.elapsed();
            if elapsed >= total_budget {
                return Err(AiError::Timeout {
                    operation: "llm_stream",
                    timeout_ms: self.ai_cfg.llm_timeout_ms,
                });
            }
            let wait_budget = if ttft_ms.is_none() {
                first_tok_budget.min(total_budget.saturating_sub(elapsed))
            } else {
                total_budget.saturating_sub(elapsed)
            };

            let next_chunk = tokio::select! {
                _ = cancel.cancelled() => return Err(AiError::Cancelled),
                res = tokio::time::timeout(wait_budget, resp.chunk()) => {
                    match res {
                        Ok(Ok(opt)) => opt,
                        Ok(Err(err)) => {
                            return Err(AiError::Inference(format!("local LLM SSE stream error: {err}")));
                        }
                        Err(_) => {
                            return Err(AiError::Timeout {
                                operation: if ttft_ms.is_none() { "llm_ttft" } else { "llm_stream" },
                                timeout_ms: wait_budget.as_millis() as u64,
                            });
                        }
                    }
                }
            };

            let Some(bytes) = next_chunk else {
                break;
            };
            line_bytes.extend_from_slice(&bytes);

            while let Some(nl_pos) = line_bytes.iter().position(|&b| b == b'\n') {
                let raw_line: Vec<u8> = line_bytes.drain(..=nl_pos).collect();
                let line_str = String::from_utf8_lossy(&raw_line);
                let line = line_str.trim_end_matches(['\r', '\n']).trim();
                if line.is_empty() || line.starts_with(':') {
                    continue;
                }
                let Some(data_payload) = line.strip_prefix("data:").map(str::trim) else {
                    continue;
                };
                if data_payload == "[DONE]" {
                    saw_done = true;
                    break;
                }
                if let Ok(val) = serde_json::from_str::<JsonValue>(data_payload) {
                    if let Some(tok) = val
                        .get("usage")
                        .and_then(|u| u.get("completion_tokens"))
                        .and_then(JsonValue::as_u64)
                        .and_then(|n| u32::try_from(n).ok())
                    {
                        usage_tokens = Some(tok);
                    }
                    if let Some(delta_text) = extract_sse_delta_text(&val)
                        && !delta_text.is_empty()
                    {
                        chunk_token_count = chunk_token_count.saturating_add(1);
                        let visible = stripper.push(&delta_text);
                        if !visible.is_empty() {
                            if ttft_ms.is_none() {
                                ttft_ms = Some(t0.elapsed().as_millis() as u64);
                            }
                            full_text.push_str(&visible);
                            emit_ready_sentences(
                                chunker.push(&visible),
                                &sentence_tx,
                                &t0,
                                &mut first_sentence_ms,
                                cancel,
                            )
                            .await?;
                        }
                    }
                }
            }
        }

        // Flush any remaining partial line (e.g. non-newline-terminated final SSE frame) and
        // trailing buffered text.
        if !line_bytes.is_empty() {
            let tail_line = String::from_utf8_lossy(&line_bytes);
            if let Some(data_payload) = tail_line.trim().strip_prefix("data:").map(str::trim)
                && data_payload != "[DONE]"
                && let Ok(val) = serde_json::from_str::<JsonValue>(data_payload)
                && let Some(delta_text) = extract_sse_delta_text(&val)
                && !delta_text.is_empty()
            {
                chunk_token_count = chunk_token_count.saturating_add(1);
                let visible = stripper.push(&delta_text);
                if !visible.is_empty() {
                    if ttft_ms.is_none() {
                        ttft_ms = Some(t0.elapsed().as_millis() as u64);
                    }
                    full_text.push_str(&visible);
                    emit_ready_sentences(
                        chunker.push(&visible),
                        &sentence_tx,
                        &t0,
                        &mut first_sentence_ms,
                        cancel,
                    )
                    .await?;
                }
            }
        }

        let rem_visible = stripper.flush();
        if !rem_visible.is_empty() {
            if ttft_ms.is_none() {
                ttft_ms = Some(t0.elapsed().as_millis() as u64);
            }
            full_text.push_str(&rem_visible);
            emit_ready_sentences(
                chunker.push(&rem_visible),
                &sentence_tx,
                &t0,
                &mut first_sentence_ms,
                cancel,
            )
            .await?;
        }

        if let Some(last_sentence) = chunker.flush() {
            emit_ready_sentences(
                vec![last_sentence],
                &sentence_tx,
                &t0,
                &mut first_sentence_ms,
                cancel,
            )
            .await?;
        }

        let trimmed = full_text.trim().to_string();
        if trimmed.is_empty() {
            return Err(AiError::Inference(
                "local LLM returned empty response".to_string(),
            ));
        }

        let total_ms = t0.elapsed().as_millis() as u64;
        let tokens_generated = usage_tokens.unwrap_or(chunk_token_count.max(1));
        let tokens_per_sec = if total_ms > 0 {
            (tokens_generated as f32) / (total_ms as f32 / 1000.0)
        } else {
            tokens_generated as f32
        };

        let metrics = LlmStreamMetrics {
            ttft_ms: ttft_ms.unwrap_or(total_ms),
            first_sentence_ms: first_sentence_ms.unwrap_or(total_ms),
            total_ms,
            tokens_generated,
            tokens_per_sec,
        };
        tracing::info!(
            ttft_ms = metrics.ttft_ms,
            first_sentence_ms = metrics.first_sentence_ms,
            total_ms = metrics.total_ms,
            tokens_generated = metrics.tokens_generated,
            tokens_per_sec = metrics.tokens_per_sec,
            lang = %req.lang,
            age = ?req.age,
            "Local LLM SSE completion finished"
        );

        Ok(LlmAnswer {
            text: trimmed,
            metrics,
        })
    }
}

fn extract_sse_delta_text(val: &JsonValue) -> Option<String> {
    let choice0 = val.get("choices")?.as_array()?.first()?;
    if let Some(content) = choice0
        .get("delta")
        .and_then(|d| d.get("content"))
        .and_then(JsonValue::as_str)
    {
        return Some(content.to_string());
    }
    choice0
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(JsonValue::as_str)
        .map(str::to_string)
}

async fn emit_ready_sentences(
    sentences: Vec<String>,
    tx: &Option<mpsc::Sender<String>>,
    t0: &Instant,
    first_sentence_ms: &mut Option<u64>,
    cancel: &CancellationToken,
) -> Result<(), AiError> {
    let Some(sender) = tx.as_ref() else {
        return Ok(());
    };
    for s in sentences {
        if first_sentence_ms.is_none() {
            *first_sentence_ms = Some(t0.elapsed().as_millis() as u64);
        }
        tokio::select! {
            _ = cancel.cancelled() => return Err(AiError::Cancelled),
            res = sender.send(s) => {
                if res.is_err() {
                    return Err(AiError::Cancelled);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn think_tag_stripper_handles_split_tags_and_utf8_tamil() {
        let mut s = ThinkTagStripper::new();
        let mut visible = String::new();
        for piece in [
            "<thi",
            "nk>internal ",
            "reasoning\n",
            "</th",
            "ink>வணக்கம்",
            " நண்பரே.",
            " அடுத்த <t",
            "வரி.",
        ] {
            visible.push_str(&s.push(piece));
        }
        visible.push_str(&s.flush());
        assert_eq!(visible, "வணக்கம் நண்பரே. அடுத்த <tவரி.");
    }

    #[test]
    fn sentence_chunker_splits_tamil_english_sentences_and_long_clauses() {
        let mut c = LlmSentenceChunker::new();
        let mut out = Vec::new();
        for tok in [
            "அகர ",
            "முதல ",
            "எழுத்தெல்லாம் ",
            "ஆதி.",
            " அடுத்த ",
            "பகுதி",
            " மிக ",
            "நீளமான ",
            "வாக்கியமாக ",
            "இருப்பதால் ",
            "இங்கே, ",
            "நாம் ",
            "தொடரலாம்.",
            " Speed ",
            "1.25x!",
        ] {
            out.extend(c.push(tok));
        }
        if let Some(tail) = c.flush() {
            out.push(tail);
        }
        assert_eq!(out[0], "அகர முதல எழுத்தெல்லாம் ஆதி.");
        assert!(
            out.iter().any(|s| s.contains("1.25x!")),
            "decimal 1.25x must stay unsplit: {out:?}"
        );
        assert!(out.len() >= 3, "expected >=3 chunks, got {out:?}");
    }

    #[test]
    fn gguf_discovery_prefers_qwen35_2b_q4km_and_deprioritizes_qwen25() {
        let dir = TempDir::new().expect("tempdir");
        let llm_dir = dir.path().join("llm");
        fs::create_dir_all(&llm_dir).unwrap();
        fs::write(llm_dir.join("Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"), b"old").unwrap();
        fs::write(llm_dir.join("Qwen3-1.7B-Q4_K_M.gguf"), b"fallback").unwrap();
        fs::write(llm_dir.join("Qwen3.5-2B-mmproj-F16.gguf"), b"proj").unwrap();
        fs::write(llm_dir.join("Qwen3.5-2B-Q4_K_M.gguf"), b"target").unwrap();

        let cfg = AiConfig::default();
        let picked = discover_llm_gguf_model(dir.path(), &cfg).expect("gguf");
        assert_eq!(
            picked.file_name().and_then(|n| n.to_str()),
            Some("Qwen3.5-2B-Q4_K_M.gguf")
        );
    }

    #[test]
    fn llama_server_command_binds_loopback_port_and_ld_library_path() {
        let dir = TempDir::new().expect("tempdir");
        let bin_dir = dir.path().join("bin").join(std::env::consts::ARCH);
        fs::create_dir_all(&bin_dir).unwrap();
        let bin = bin_dir.join("llama-server");
        fs::write(&bin, b"#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&bin).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&bin, perms).unwrap();
        }

        let cfg = AiConfig::default();
        let discovered = discover_llama_server_bin(dir.path(), &cfg).expect("discover arch bin");
        assert_eq!(discovered, bin);

        let model = dir.path().join("llm").join("Qwen3.5-2B-Q4_K_M.gguf");
        let cmd = build_llama_server_command(&bin, &model, "127.0.0.1", 8081, &cfg);
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args.windows(2).any(|w| w == ["--host", "127.0.0.1"]));
        assert!(args.windows(2).any(|w| w == ["--port", "8081"]));
        assert!(args.windows(2).any(|w| w == ["--reasoning", "off"]));
        assert!(args.windows(2).any(|w| w == ["--reasoning-budget", "0"]));
        let ld_env = cmd
            .get_envs()
            .find(|(k, _)| *k == "LD_LIBRARY_PATH")
            .and_then(|(_, v)| v)
            .expect("LD_LIBRARY_PATH set");
        assert!(
            ld_env
                .to_string_lossy()
                .contains(&bin_dir.to_string_lossy().into_owned())
        );
    }

    #[test]
    fn payload_disables_thinking_and_prompt_is_compact_bilingual() {
        let cfg = AiConfig {
            llm_max_tokens: 128,
            ..AiConfig::default()
        };
        let req = LlmRequest {
            query: "What does Kural 1 mean?".to_string(),
            lang: Language::English,
            age: AgeGroup::Kids,
            seed_kural: Some(1),
        };
        let body = build_chat_completion_payload(&req, &cfg);
        assert_eq!(body["stream"], true);
        assert_eq!(body["enable_thinking"], false);
        assert_eq!(body["reasoning_format"], "none");
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
        let sys = body["messages"][0]["content"].as_str().unwrap();
        assert!(sys.contains("Kural 1"));
        assert!(sys.split_whitespace().count() < 60);
    }

    #[tokio::test]
    async fn sse_client_streams_split_tamil_utf8_sentences_into_channel() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let mut req_buf = [0u8; 4096];
            let _ = sock.read(&mut req_buf).await;

            let mut sse = String::new();
            sse.push_str(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            );
            for tok in [
                "<think>ignore this</think>",
                "வணக்கம். ",
                "திருக்குறள் அறத்தைக் ",
                "கற்பிக்கிறது!",
            ] {
                let frame = json!({"choices": [{"delta": {"content": tok}}]});
                sse.push_str(&format!("data: {frame}\n\n"));
            }
            sse.push_str("data: [DONE]\n\n");

            // Intentionally write in odd 11-byte slices to test split multi-byte Tamil UTF-8!
            for chunk in sse.as_bytes().chunks(11) {
                sock.write_all(chunk).await.expect("write chunk");
                sock.flush().await.expect("flush");
            }
        });

        let cfg = AiConfig {
            llm_endpoint: format!("http://{addr}/v1/chat/completions"),
            ..AiConfig::default()
        };
        let client = LocalLlmClient::new(cfg);
        let (tx, mut rx) = mpsc::channel(8);
        let cancel = CancellationToken::new();

        let ans = client
            .stream_answer(
                &LlmRequest {
                    query: "திருக்குறள் பற்றி சொல்லுங்கள்".to_string(),
                    lang: Language::Tamil,
                    age: AgeGroup::Youth,
                    seed_kural: None,
                },
                &cancel,
                Some(tx),
            )
            .await
            .expect("sse answer");
        server.await.unwrap();

        assert_eq!(ans.text, "வணக்கம். திருக்குறள் அறத்தைக் கற்பிக்கிறது!");
        assert!(!ans.text.contains("ignore this"));
        let mut streamed = Vec::new();
        while let Some(s) = rx.recv().await {
            streamed.push(s);
        }
        assert_eq!(streamed, vec!["வணக்கம்.", "திருக்குறள் அறத்தைக் கற்பிக்கிறது!"]);
    }

    #[tokio::test]
    async fn sse_client_fails_cleanly_on_unreachable_loopback_endpoint() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_addr = listener.local_addr().unwrap();
        drop(listener);

        let cfg = AiConfig {
            llm_endpoint: format!("http://{closed_addr}/v1/chat/completions"),
            ..AiConfig::default()
        };
        let client = LocalLlmClient::new(cfg);
        let cancel = CancellationToken::new();
        let err = client
            .stream_answer(
                &LlmRequest {
                    query: "Hello".to_string(),
                    lang: Language::English,
                    age: AgeGroup::Adult,
                    seed_kural: None,
                },
                &cancel,
                None,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, AiError::Inference(_)));
    }
}
