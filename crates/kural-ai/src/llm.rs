//! Pure-Rust local LLM supervisor (`llama-server`) and OpenAI-compatible SSE streaming client.
//!
//! Designed strictly for 100% offline loopback inference (`127.0.0.1` / `localhost`) with
//! zero Ollama dependency and zero `unsafe` code.

use crate::AiError;
use kural_core::{AgeGroup, AiConfig, Language};
use serde_json::{Value as JsonValue, json};
use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const CLAUSE_SPLIT_MIN_CHARS: usize = 40;
const CLAUSE_SPLIT_MIN_WORDS: usize = 6;
const TCP_PROBE_TIMEOUT_MS: u64 = 120;
const STARTUP_HEALTH_MAX_WAIT_MS: u64 = 25_000;
const HEALTH_POLL_INTERVAL_MS: u64 = 150;
const STDERR_RING_CAP: usize = 32;

/// Verified Kural couplet and official meaning injected from `data/thirukkural.db`
/// so local 2B inference explains the real verse without guessing numbers or wording.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GroundedKuralContext {
    pub number: u16,
    pub line1_ta: String,
    pub line2_ta: String,
    pub meaning_ta: String,
    pub meaning_en: String,
    pub adhikaram_ta: String,
    pub adhikaram_en: String,
}

/// Request parameters for a streamed bilingual local LLM response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmRequest {
    pub query: String,
    pub lang: Language,
    pub age: AgeGroup,
    pub seed_kural: Option<u16>,
    pub grounded_kurals: Vec<GroundedKuralContext>,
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

const fn llama_server_bin_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

const fn llama_shared_lib_env_var() -> &'static str {
    if cfg!(target_os = "windows") {
        "PATH"
    } else if cfg!(target_os = "macos") {
        "DYLD_LIBRARY_PATH"
    } else {
        "LD_LIBRARY_PATH"
    }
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

    let bin_name = llama_server_bin_name();
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join(bin_name));
        candidates.push(dir.join("bin").join(bin_name));
        if cfg!(target_os = "macos") {
            candidates.push(dir.join("../Resources/bin").join(bin_name));
        }
    }
    candidates.push(models_dir.join("llm").join(bin_name));
    candidates.push(
        models_dir
            .join("bin")
            .join(std::env::consts::ARCH)
            .join(bin_name),
    );
    if std::env::consts::ARCH == "aarch64" {
        candidates.push(models_dir.join("bin").join("arm64").join(bin_name));
    }
    if let Some(share_root) = models_dir.parent() {
        candidates.push(share_root.join("bin").join(bin_name));
    }
    if cfg!(unix) {
        candidates.push(PathBuf::from(
            "/usr/share/raspi-thiruvalluvar/bin/llama-server",
        ));
        candidates.push(PathBuf::from("/opt/raspi-thiruvalluvar/bin/llama-server"));
    }

    for candidate in candidates {
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }

    find_on_path(Path::new(bin_name))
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

/// Derive the loopback `/health` URL from a `/v1/chat/completions` URL.
#[must_use]
pub fn health_endpoint_for(chat_endpoint: &str) -> Option<String> {
    let (host, port) = parse_loopback_host_port(chat_endpoint)?;
    if host.contains(':') {
        Some(format!("http://[{host}]:{port}/health"))
    } else {
        Some(format!("http://{host}:{port}/health"))
    }
}

fn probe_health_ready_sync(host: &str, port: u16) -> bool {
    let addr_str = if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    let Ok(addr) = addr_str.parse::<SocketAddr>() else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(120)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));
    let req = format!("GET /health HTTP/1.1\r\nHost: {addr_str}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 64];
    let Ok(n) = stream.read(&mut buf) else {
        return false;
    };
    let head = String::from_utf8_lossy(&buf[..n]);
    head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200")
}

fn spawn_stderr_drain(stderr: ChildStderr, ring: Arc<Mutex<VecDeque<String>>>) -> JoinHandle<()> {
    std::thread::Builder::new()
        .name("llama-stderr-reader".to_string())
        .spawn(move || {
            let reader = BufReader::new(stderr);
            for line_res in reader.lines() {
                let Ok(line) = line_res else {
                    break;
                };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let lower = trimmed.to_ascii_lowercase();
                if lower.contains("error")
                    || lower.contains("warn")
                    || lower.contains("fail")
                    || lower.contains("listening")
                    || lower.contains("load")
                {
                    tracing::warn!(target: "llama_server", line = %trimmed, "llama-server stderr");
                }
                if let Ok(mut guard) = ring.lock() {
                    if guard.len() >= STDERR_RING_CAP {
                        guard.pop_front();
                    }
                    guard.push_back(trimmed.to_string());
                }
            }
        })
        .unwrap_or_else(|_| std::thread::spawn(|| {}))
}

/// Process guard owning an auto-spawned bundled `llama-server` subprocess.
///
/// Terminates the child server cleanly on [`Self::shutdown`] or [`Drop`].
pub struct LlamaServerGuard {
    child: Option<Child>,
    endpoint: String,
    server_bin: PathBuf,
    model_path: PathBuf,
    stderr_ring: Arc<Mutex<VecDeque<String>>>,
    stderr_thread: Option<JoinHandle<()>>,
}

impl LlamaServerGuard {
    /// Auto-spawn bundled `llama-server` on loopback if `ai_cfg.llm_auto_spawn` is `true`,
    /// no local listener is already active, and both `llama-server` and `.gguf` model exist.
    pub fn start_if_configured(models_dir: &Path, ai_cfg: &AiConfig) -> Option<Self> {
        #[cfg(target_os = "android")]
        {
            let _ = (models_dir, ai_cfg);
            tracing::info!(
                "Skipping llama-server subprocess spawn on Android (SELinux W^X restriction)"
            );
            return None;
        }
        #[cfg(not(target_os = "android"))]
        {
            Self::start_if_configured_desktop(models_dir, ai_cfg)
        }
    }

    #[cfg(not(target_os = "android"))]
    fn start_if_configured_desktop(models_dir: &Path, ai_cfg: &AiConfig) -> Option<Self> {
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

        let stderr_ring = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_RING_CAP)));
        let stderr_thread = child
            .stderr
            .take()
            .map(|se| spawn_stderr_drain(se, Arc::clone(&stderr_ring)));

        // Poll `/health` cleanly instead of a fixed 25 ms sleep while catching early exit.
        let deadline = Instant::now() + Duration::from_millis(STARTUP_HEALTH_MAX_WAIT_MS);
        let mut health_ready = false;
        while Instant::now() < deadline {
            if let Ok(Some(status)) = child.try_wait() {
                if let Some(handle) = stderr_thread {
                    let _ = handle.join();
                }
                let recent: Vec<String> = stderr_ring
                    .lock()
                    .map(|g| g.iter().cloned().collect())
                    .unwrap_or_default();
                tracing::warn!(
                    bin = %server_bin.display(),
                    %status,
                    stderr = ?recent,
                    "Bundled llama-server exited during startup"
                );
                return None;
            }
            if probe_health_ready_sync(&host, port) {
                health_ready = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(HEALTH_POLL_INTERVAL_MS));
        }

        tracing::info!(
            pid = child.id(),
            bin = %server_bin.display(),
            model = %model_path.display(),
            threads = ai_cfg.llm_threads,
            ctx_size = ai_cfg.llm_ctx_size,
            port,
            health_ready,
            "Spawned bundled offline llama-server"
        );

        Some(Self {
            child: Some(child),
            endpoint: ai_cfg.llm_endpoint.clone(),
            server_bin,
            model_path,
            stderr_ring,
            stderr_thread,
        })
    }

    /// Snapshot recent bounded stderr diagnostic lines captured from `llama-server`.
    #[must_use]
    pub fn recent_stderr(&self) -> Vec<String> {
        self.stderr_ring
            .lock()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default()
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
            if let Some(handle) = self.stderr_thread.take() {
                let _ = handle.join();
            }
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
        "--parallel",
        "1",
        // Keep cold startup fast on Pi 4B; skip synthetic warmup pass at boot (warmup can be
        // performed on-demand or enabled by dropping this flag on faster desktop hosts).
        "--no-warmup",
        "--poll",
        "0",
        "-b",
        "256",
        "-ub",
        "128",
        "--reasoning",
        "off",
        "--reasoning-budget",
        "0",
        "--no-webui",
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::piped());

    if let Some(bin_dir) = server_bin.parent().filter(|p| !p.as_os_str().is_empty()) {
        let lib_env = llama_shared_lib_env_var();
        let mut paths = vec![bin_dir.to_path_buf()];
        if let Some(existing) = std::env::var_os(lib_env) {
            paths.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            cmd.env(lib_env, joined);
        }
    }
    cmd
}

/// Build a compact bilingual, age-tier-aware Thiruvalluvar system prompt grounded in
/// verified `data/thirukkural.db` couplets whenever matching records exist.
#[must_use]
pub fn build_system_prompt(
    lang: Language,
    age: AgeGroup,
    seed_kural: Option<u16>,
    grounded_kurals: &[GroundedKuralContext],
) -> String {
    let grounding_block = if grounded_kurals.is_empty() {
        String::new()
    } else {
        let mut s = String::new();
        for g in grounded_kurals.iter().take(1) {
            match lang {
                Language::Tamil => {
                    s.push_str(&format!(
                        "\n[சரிபார்க்கப்பட்ட குறள் #{} ({})] \"{}\" / \"{}\" | பொருள்: {}",
                        g.number,
                        g.adhikaram_ta.trim(),
                        g.line1_ta.trim(),
                        g.line2_ta.trim(),
                        g.meaning_ta.trim()
                    ));
                }
                Language::English => {
                    s.push_str(&format!(
                        "\n[Verified Kural #{} ({})] Official meaning: {}",
                        g.number,
                        g.adhikaram_en.trim(),
                        g.meaning_en.trim()
                    ));
                }
            }
        }
        s
    };

    match lang {
        Language::Tamil => {
            let audience = match age {
                AgeGroup::Kids => "சிறுவருக்கு எளிய, இனிய கொடுந்தமிழ் கதை நடையில்",
                AgeGroup::Youth => "மாணவர் மற்றும் இளைஞருக்கு நடைமுறை வாழ்க்கை உதாரணத்துடன் எளிய கொடுந்தமிழில்",
                AgeGroup::Adult => "பெரியோருக்கும் அறிஞருக்கும் ஆழமான, தெளிவான கொடுந்தமிழ் விளக்கத்துடன்",
            };
            if !grounded_kurals.is_empty() {
                format!(
                    "நீங்கள் திருவள்ளுவர் அறிவுத்துணை. கீழே உள்ள சரிபார்க்கப்பட்ட குறள் மற்றும் பொருளை மட்டுமே அடிப்படையாகக் கொண்டு {audience} 2 முதல் 4 தெளிவான வாக்கியங்களில் விளக்குங்கள். குறள் வரிகளை மட்டும் செந்தமிழில் சரியாகக் குறிப்பிட்டு, விளக்கத்தை ஆங்கில எழுத்துகள் இல்லாத தூய பேச்சுத் தமிழில் மட்டும் கூறுங்கள். வேறு குறள் எண்களைக் கற்பனையாகக் கூறாதீர்கள். புள்ளிகள், நட்சத்திரங்கள், ஈமோஜி தவிர்க்கவும்.{grounding_block}"
                )
            } else {
                let focus = seed_kural
                    .map(|n| format!("குறள் {n} குறித்து "))
                    .unwrap_or_default();
                format!(
                    "நீங்கள் திருவள்ளுவர் அறிவுத்துணை. {focus}{audience} 2 முதல் 4 தெளிவான வாக்கியங்களில் ஆங்கில எழுத்துகள் இல்லாத தூய பேச்சுத் தமிழில் மட்டும் பதில் கூறுங்கள். புள்ளிகள், நட்சத்திரங்கள், ஈமோஜி தவிர்க்கவும்."
                )
            }
        }
        Language::English => {
            let audience = match age {
                AgeGroup::Kids => "a child using simple, warm storytelling",
                AgeGroup::Youth => "a student or young adult with practical clarity",
                AgeGroup::Adult => "an adult reader with philosophical depth",
            };
            if !grounded_kurals.is_empty() {
                format!(
                    "You are Thiruvalluvar AI. Explain only the verified Kural context below in 2 to 4 concise, natural English sentences tailored for {audience}. Never invent or substitute a different Kural number. Reply in pure English only (never include Tamil script). Use plain spoken prose without markdown, lists, or emojis.{grounding_block}"
                )
            } else {
                let focus = seed_kural
                    .map(|n| format!("Focus on Kural {n} when relevant. "))
                    .unwrap_or_default();
                format!(
                    "You are Thiruvalluvar AI. {focus}Answer in 2 to 4 concise, natural English sentences tailored for {audience}. Reply in pure English only (never include Tamil script). Use plain spoken prose without markdown, lists, or emojis."
                )
            }
        }
    }
}

/// Construct the OpenAI-compatible `/v1/chat/completions` streaming request JSON with thinking disabled.
#[must_use]
pub fn build_chat_completion_payload(req: &LlmRequest, ai_cfg: &AiConfig) -> JsonValue {
    let sys_prompt = build_system_prompt(req.lang, req.age, req.seed_kural, &req.grounded_kurals);
    json!({
        "model": ai_cfg.llm_model_name,
        "stream": true,
        "temperature": ai_cfg.llm_temperature,
        "top_p": 0.9,
        "repeat_penalty": 1.15,
        "presence_penalty": 0.1,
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
                // End of current buffer: emit `?`/`!`/`।` immediately. For `.`, also emit
                // immediately when it ends a real word (>= 4 Unicode chars, no earlier `.` in the
                // token, and not after a digit) so Sentence 1 is never stalled waiting for another
                // token; keep waiting 1 token after short abbreviations (`Dr.`, `மு.வ.`) or digits.
                if ch != '.' {
                    return Some(next_byte);
                }
                if !prev_digit {
                    let token_start = chars[..i]
                        .iter()
                        .rposition(|&(_, c)| c.is_whitespace())
                        .map_or(0, |pos| pos + 1);
                    let token_slice = &chars[token_start..i];
                    if token_slice.len() >= 4 && !token_slice.iter().any(|&(_, c)| c == '.') {
                        return Some(next_byte);
                    }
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

    /// Poll loopback `llama-server` `/health` until HTTP 200 or `max_wait` expires.
    pub async fn wait_for_server_ready(
        &self,
        max_wait: Duration,
        cancel: &CancellationToken,
    ) -> Result<(), AiError> {
        let Some(health_url) = health_endpoint_for(&self.ai_cfg.llm_endpoint) else {
            return Ok(());
        };
        let deadline = Instant::now() + max_wait;
        loop {
            if cancel.is_cancelled() {
                return Err(AiError::Cancelled);
            }
            let probe = tokio::select! {
                _ = cancel.cancelled() => return Err(AiError::Cancelled),
                res = self.http.get(&health_url).timeout(Duration::from_millis(500)).send() => res,
            };
            if let Ok(resp) = probe
                && resp.status().is_success()
            {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(AiError::Timeout {
                    operation: "llm_health",
                    timeout_ms: max_wait.as_millis() as u64,
                });
            }
            tokio::select! {
                _ = cancel.cancelled() => return Err(AiError::Cancelled),
                () = tokio::time::sleep(Duration::from_millis(200)) => {}
            }
        }
    }

    /// Stream an OpenAI SSE chat completion, retrying once on transient warmup (`503`/connect)
    /// or empty `<think>`-stripped responses while forwarding ready sentences into `sentence_tx`.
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
        match self
            .stream_answer_attempt(req, &payload, cancel, sentence_tx.clone())
            .await
        {
            Ok(ans) => Ok(ans),
            Err(AttemptFailure {
                err,
                retryable,
                wait_health_ms,
            }) => {
                if !retryable || cancel.is_cancelled() {
                    return Err(err);
                }
                tracing::warn!(
                    reason = %err,
                    wait_health_ms,
                    query = %req.query.trim(),
                    "Transient local LLM failure; retrying once"
                );
                if wait_health_ms > 0 {
                    let cap = Duration::from_millis(
                        self.ai_cfg.llm_first_token_timeout_ms.min(wait_health_ms),
                    );
                    let _ = self.wait_for_server_ready(cap, cancel).await;
                }
                match self
                    .stream_answer_attempt(req, &payload, cancel, sentence_tx)
                    .await
                {
                    Ok(ans) => Ok(ans),
                    Err(second) => Err(second.err),
                }
            }
        }
    }

    async fn stream_answer_attempt(
        &self,
        req: &LlmRequest,
        payload: &JsonValue,
        cancel: &CancellationToken,
        sentence_tx: Option<mpsc::Sender<String>>,
    ) -> Result<LlmAnswer, AttemptFailure> {
        let t0 = Instant::now();
        let total_budget = Duration::from_millis(self.ai_cfg.llm_timeout_ms.max(1));
        let first_tok_budget = Duration::from_millis(self.ai_cfg.llm_first_token_timeout_ms.max(1));

        let send_fut = self
            .http
            .post(&self.ai_cfg.llm_endpoint)
            .json(payload)
            .send();

        let resp = tokio::select! {
            _ = cancel.cancelled() => {
                return Err(AttemptFailure::fatal(AiError::Cancelled));
            }
            res = tokio::time::timeout(first_tok_budget, send_fut) => {
                match res {
                    Ok(Ok(r)) => r,
                    Ok(Err(err)) => {
                        let lower = err.to_string().to_ascii_lowercase();
                        let category = if lower.contains("refused") {
                            "connect_refused"
                        } else if err.is_connect() {
                            "connect_unreachable"
                        } else if err.is_timeout() {
                            "connect_timeout"
                        } else {
                            "request_error"
                        };
                        return Err(AttemptFailure {
                            err: AiError::Inference(format!(
                                "{category}: local LLM endpoint '{}' unreachable: {err}",
                                self.ai_cfg.llm_endpoint
                            )),
                            retryable: err.is_connect(),
                            wait_health_ms: if err.is_connect() { 350 } else { 0 },
                        });
                    }
                    Err(_) => {
                        return Err(AttemptFailure::fatal(AiError::Timeout {
                            operation: "llm_connect",
                            timeout_ms: self.ai_cfg.llm_first_token_timeout_ms,
                        }));
                    }
                }
            }
        };

        let status = resp.status();
        if !status.is_success() {
            let status_u16 = status.as_u16();
            let is_503 = status_u16 == 503;
            let body_snippet = tokio::time::timeout(Duration::from_millis(500), resp.text())
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or_default();
            let body_lower = body_snippet.to_ascii_lowercase();
            let err = if is_503 && body_lower.contains("loading") {
                AiError::Inference(format!(
                    "startup_loading: http_503: local LLM returned HTTP {status} (loading model)"
                ))
            } else if is_503 {
                AiError::Inference(format!("http_503: local LLM returned HTTP {status}"))
            } else {
                AiError::Inference(format!(
                    "http_{status_u16}: local LLM returned HTTP {status}"
                ))
            };
            return Err(AttemptFailure {
                err,
                retryable: is_503,
                wait_health_ms: if is_503 { 8_000 } else { 0 },
            });
        }

        let mut resp = resp;
        let mut line_bytes: Vec<u8> = Vec::with_capacity(1024);
        let mut raw_char_count: usize = 0;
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
                return Err(AttemptFailure::fatal(AiError::Cancelled));
            }
            let elapsed = t0.elapsed();
            if elapsed >= total_budget {
                return Err(AttemptFailure::fatal(AiError::Timeout {
                    operation: "llm_stream",
                    timeout_ms: self.ai_cfg.llm_timeout_ms,
                }));
            }
            let wait_budget = if ttft_ms.is_none() {
                first_tok_budget.min(total_budget.saturating_sub(elapsed))
            } else {
                total_budget.saturating_sub(elapsed)
            };

            let next_chunk = tokio::select! {
                _ = cancel.cancelled() => {
                    return Err(AttemptFailure::fatal(AiError::Cancelled));
                }
                res = tokio::time::timeout(wait_budget, resp.chunk()) => {
                    match res {
                        Ok(Ok(opt)) => opt,
                        Ok(Err(err)) => {
                            return Err(AttemptFailure::fatal(AiError::Inference(format!(
                                "stream_error: local LLM SSE stream error: {err}"
                            ))));
                        }
                        Err(_) => {
                            return Err(AttemptFailure::fatal(AiError::Timeout {
                                operation: if ttft_ms.is_none() { "llm_ttft" } else { "llm_stream" },
                                timeout_ms: wait_budget.as_millis() as u64,
                            }));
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
                        raw_char_count += delta_text.chars().count();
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
                            .await
                            .map_err(AttemptFailure::fatal)?;
                        }
                    }
                }
            }
        }

        if !line_bytes.is_empty() {
            let tail_line = String::from_utf8_lossy(&line_bytes);
            if let Some(data_payload) = tail_line.trim().strip_prefix("data:").map(str::trim)
                && data_payload != "[DONE]"
                && let Ok(val) = serde_json::from_str::<JsonValue>(data_payload)
                && let Some(delta_text) = extract_sse_delta_text(&val)
                && !delta_text.is_empty()
            {
                raw_char_count += delta_text.chars().count();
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
                    .await
                    .map_err(AttemptFailure::fatal)?;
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
            .await
            .map_err(AttemptFailure::fatal)?;
        }

        if let Some(last_sentence) = chunker.flush() {
            emit_ready_sentences(
                vec![last_sentence],
                &sentence_tx,
                &t0,
                &mut first_sentence_ms,
                cancel,
            )
            .await
            .map_err(AttemptFailure::fatal)?;
        }

        let trimmed = full_text.trim().to_string();
        if trimmed.is_empty() {
            tracing::warn!(
                raw_chars = raw_char_count,
                stripped_chars = 0_usize,
                "local LLM returned empty visible output after think stripping"
            );
            let category = if raw_char_count > 0 {
                "empty_after_strip"
            } else {
                "empty_response"
            };
            return Err(AttemptFailure {
                err: AiError::Inference(format!(
                    "{category}: local LLM returned empty response (raw_chars={raw_char_count})"
                )),
                retryable: true,
                wait_health_ms: 0,
            });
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
            raw_chars = raw_char_count,
            stripped_chars = trimmed.chars().count(),
            lang = %req.lang,
            age = ?req.age,
            grounded_count = req.grounded_kurals.len(),
            "Local LLM SSE completion finished"
        );

        Ok(LlmAnswer {
            text: trimmed,
            metrics,
        })
    }
}

struct AttemptFailure {
    err: AiError,
    retryable: bool,
    wait_health_ms: u64,
}

impl AttemptFailure {
    fn fatal(err: AiError) -> Self {
        Self {
            err,
            retryable: false,
            wait_health_ms: 0,
        }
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

        // Genuine sentence-ending `.` emits immediately without waiting for the next token;
        // short abbreviations (`Dr.`, `மு.வ.`) and trailing digits (`1.`) still wait.
        let mut c2 = LlmSentenceChunker::new();
        assert_eq!(c2.push("இது ஒரு நல்ல பொருள்."), vec!["இது ஒரு நல்ல பொருள்."]);
        assert!(c2.push("Dr.").is_empty());
        assert_eq!(c2.flush().as_deref(), Some("Dr."));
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
        let bin = bin_dir.join(llama_server_bin_name());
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
        assert!(args.windows(2).any(|w| w == ["--parallel", "1"]));
        assert!(args.iter().any(|a| a == "--no-warmup"));
        assert!(args.windows(2).any(|w| w == ["--poll", "0"]));
        assert!(args.windows(2).any(|w| w == ["-b", "256"]));
        assert!(args.windows(2).any(|w| w == ["-ub", "128"]));
        assert!(args.windows(2).any(|w| w == ["--reasoning", "off"]));
        assert!(args.windows(2).any(|w| w == ["--reasoning-budget", "0"]));
        assert!(args.iter().any(|a| a == "--no-webui"));
        assert_eq!(STARTUP_HEALTH_MAX_WAIT_MS, 25_000);
        let expected_lib_env = llama_shared_lib_env_var();
        let ld_env = cmd
            .get_envs()
            .find(|(k, _)| *k == expected_lib_env)
            .and_then(|(_, v)| v)
            .expect("shared library search path env set");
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
            grounded_kurals: vec![GroundedKuralContext {
                number: 1,
                line1_ta: "அகர முதல எழுத்தெல்லாம் ஆதி".to_string(),
                line2_ta: "பகவன் முதற்றே உலகு.".to_string(),
                meaning_ta: "எழுத்துக்களுக்கு அகரம் அடிப்படை.".to_string(),
                meaning_en: "As the letter A is first of all letters, the eternal God is first in the world.".to_string(),
                adhikaram_ta: "கடவுள் வாழ்த்து".to_string(),
                adhikaram_en: "Praise of God".to_string(),
            }],
        };
        let body = build_chat_completion_payload(&req, &cfg);
        assert_eq!(body["stream"], true);
        assert_eq!(body["enable_thinking"], false);
        assert_eq!(body["reasoning_format"], "none");
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(body["repeat_penalty"], 1.15);
        assert_eq!(body["presence_penalty"], 0.1);
        assert_eq!(body["top_p"], 0.9);
        let sys = body["messages"][0]["content"].as_str().unwrap();
        assert!(sys.contains("Verified Kural #1 (Praise of God)"));
        assert!(sys.contains(&req.grounded_kurals[0].meaning_en));
        assert!(sys.contains("Reply in pure English only (never include Tamil script)."));
        assert!(!sys.contains("அகர முதல"));
        assert!(
            !sys.chars().any(|c| ('\u{0B80}'..='\u{0BFF}').contains(&c)),
            "English system prompt leaked Tamil script: {sys}"
        );
    }

    #[test]
    fn tamil_and_english_prompts_enforce_strict_script_isolation() {
        let grounded = vec![GroundedKuralContext {
            number: 50,
            line1_ta: "வையத்துள் வாழ்வாங்கு வாழ்பவன் வான்உறையுள்".to_string(),
            line2_ta: "தெய்வத்துள் வைக்கப் படும்.".to_string(),
            meaning_ta: "இல்லற நெறிப்படி வாழ்பவன் வானுலகத் தெய்வத்திற்கு இணையாக மதிக்கப்படுவான்.".to_string(),
            meaning_en: "He who lives virtuously on earth will be ranked among the gods in heaven."
                .to_string(),
            adhikaram_ta: "இல்வாழ்க்கை".to_string(),
            adhikaram_en: "Domestic Virtue".to_string(),
        }];

        for age in [AgeGroup::Kids, AgeGroup::Youth, AgeGroup::Adult] {
            let ta_grounded = build_system_prompt(Language::Tamil, age, Some(50), &grounded);
            assert!(ta_grounded.contains("நீங்கள் திருவள்ளுவர் அறிவுத்துணை."));
            assert!(ta_grounded.contains("சரிபார்க்கப்பட்ட குறள் #50"));
            assert!(
                !ta_grounded.chars().any(|c| c.is_ascii_alphabetic()),
                "Tamil grounded prompt leaked ASCII Latin: {ta_grounded}"
            );

            let ta_ungrounded = build_system_prompt(Language::Tamil, age, Some(50), &[]);
            assert!(ta_ungrounded.contains("நீங்கள் திருவள்ளுவர் அறிவுத்துணை."));
            assert!(
                !ta_ungrounded.chars().any(|c| c.is_ascii_alphabetic()),
                "Tamil ungrounded prompt leaked ASCII Latin: {ta_ungrounded}"
            );

            let en_grounded = build_system_prompt(Language::English, age, Some(50), &grounded);
            assert!(en_grounded.contains("Verified Kural #50 (Domestic Virtue)"));
            assert!(
                en_grounded.contains("Reply in pure English only (never include Tamil script).")
            );
            assert!(
                !en_grounded
                    .chars()
                    .any(|c| ('\u{0B80}'..='\u{0BFF}').contains(&c)),
                "English grounded prompt leaked Tamil script: {en_grounded}"
            );

            let en_ungrounded = build_system_prompt(Language::English, age, Some(50), &[]);
            assert!(
                en_ungrounded.contains("Reply in pure English only (never include Tamil script).")
            );
            assert!(
                !en_ungrounded
                    .chars()
                    .any(|c| ('\u{0B80}'..='\u{0BFF}').contains(&c)),
                "English ungrounded prompt leaked Tamil script: {en_ungrounded}"
            );
        }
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
                    grounded_kurals: Vec::new(),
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
                    grounded_kurals: Vec::new(),
                },
                &cancel,
                None,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, AiError::Inference(_)));
        assert!(
            err.to_string().contains("connect_refused")
                || err.to_string().contains("connect_unreachable"),
            "expected categorized connect failure, got: {err}"
        );
    }

    #[tokio::test]
    async fn sse_client_retries_once_on_503_after_health_ready_and_on_empty_think() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            // Connection 1: POST -> 503 Loading model
            let (mut s1, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 2048];
            let _ = s1.read(&mut buf).await;
            s1.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 7\r\nConnection: close\r\n\r\nloading").await.unwrap();
            drop(s1);

            // Connection 2: GET /health -> 200 OK
            let (mut s2, _) = listener.accept().await.unwrap();
            let _ = s2.read(&mut buf).await;
            s2.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                .await
                .unwrap();
            drop(s2);

            // Connection 3: POST -> SSE with only <think> (empty visible)
            let (mut s3, _) = listener.accept().await.unwrap();
            let _ = s3.read(&mut buf).await;
            let sse_empty = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"<think>only thought</think>\"}}]}\n\ndata: [DONE]\n\n";
            s3.write_all(sse_empty.as_bytes()).await.unwrap();
            drop(s3);

            // Notice empty response triggers retry of `stream_answer` from caller?
            // Actually `stream_answer` retries once internally, so test each retry path cleanly:
        });

        let cfg = AiConfig {
            llm_endpoint: format!("http://{addr}/v1/chat/completions"),
            ..AiConfig::default()
        };
        let client = LocalLlmClient::new(cfg);
        let cancel = CancellationToken::new();

        // First test: 503 -> /health 200 -> retry gets empty <think> -> fails cleanly as Inference error.
        let res_err = client
            .stream_answer(
                &LlmRequest {
                    query: "Explain Kural 50".to_string(),
                    lang: Language::English,
                    age: AgeGroup::Youth,
                    seed_kural: Some(50),
                    grounded_kurals: Vec::new(),
                },
                &cancel,
                None,
            )
            .await
            .unwrap_err();
        server.await.unwrap();
        assert!(matches!(res_err, AiError::Inference(_)));
        assert!(
            res_err.to_string().contains("empty_after_strip"),
            "expected empty_after_strip category, got: {res_err}"
        );

        // Second test: 503 -> /health 200 -> retry succeeds with grounded answer.
        let listener2 = TcpListener::bind("127.0.0.1:0").await.expect("bind2");
        let addr2 = listener2.local_addr().unwrap();
        let server2 = tokio::spawn(async move {
            let mut buf = [0u8; 2048];
            let (mut s1, _) = listener2.accept().await.unwrap();
            let _ = s1.read(&mut buf).await;
            s1.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 7\r\nConnection: close\r\n\r\nloading").await.unwrap();
            drop(s1);

            let (mut s2, _) = listener2.accept().await.unwrap();
            let _ = s2.read(&mut buf).await;
            s2.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                .await
                .unwrap();
            drop(s2);

            let (mut s3, _) = listener2.accept().await.unwrap();
            let _ = s3.read(&mut buf).await;
            let sse_ok = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"Kural 50 celebrates harmonious family life.\"}}]}\n\ndata: [DONE]\n\n";
            s3.write_all(sse_ok.as_bytes()).await.unwrap();
            drop(s3);
        });
        let client2 = LocalLlmClient::new(AiConfig {
            llm_endpoint: format!("http://{addr2}/v1/chat/completions"),
            ..AiConfig::default()
        });
        let ans = client2
            .stream_answer(
                &LlmRequest {
                    query: "Explain Kural 50".to_string(),
                    lang: Language::English,
                    age: AgeGroup::Youth,
                    seed_kural: Some(50),
                    grounded_kurals: Vec::new(),
                },
                &cancel,
                None,
            )
            .await
            .expect("retry after 503 + /health should succeed");
        server2.await.unwrap();
        assert_eq!(ans.text, "Kural 50 celebrates harmonious family life.");
    }

    #[test]
    fn build_system_prompt_grounds_at_most_one_primary_kural() {
        let grounded = vec![
            GroundedKuralContext {
                number: 1,
                line1_ta: "அகர முதல எழுத்தெல்லாம் ஆதி".to_string(),
                line2_ta: "பகவன் முதற்றே உலகு.".to_string(),
                meaning_ta: "எழுத்துக்களுக்கு அகரம் அடிப்படை.".to_string(),
                meaning_en: "As A is first of letters, God is first in the world.".to_string(),
                adhikaram_ta: "கடவுள் வாழ்த்து".to_string(),
                adhikaram_en: "Praise of God".to_string(),
            },
            GroundedKuralContext {
                number: 2,
                line1_ta: "கற்றதனால் ஆய பயனென்கொல்".to_string(),
                line2_ta: "வாலறிவன் நற்றாள் தொழாஅர் எனின்.".to_string(),
                meaning_ta: "இறைவனைத் தொழாதவர் கற்றதால் பயனில்லை.".to_string(),
                meaning_en: "What profit is learning if one does not worship the pure wise one?"
                    .to_string(),
                adhikaram_ta: "கடவுள் வாழ்த்து".to_string(),
                adhikaram_en: "Praise of God".to_string(),
            },
        ];
        let en = build_system_prompt(Language::English, AgeGroup::Adult, Some(1), &grounded);
        assert!(en.contains("Verified Kural #1"));
        assert!(!en.contains("Verified Kural #2"));
        let ta = build_system_prompt(Language::Tamil, AgeGroup::Adult, Some(1), &grounded);
        assert!(ta.contains("சரிபார்க்கப்பட்ட குறள் #1"));
        assert!(!ta.contains("சரிபார்க்கப்பட்ட குறள் #2"));
    }

    #[tokio::test]
    async fn sse_client_categorizes_503_loading_and_ttft_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let mut buf = [0u8; 2048];
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                if req.starts_with("GET /health") {
                    sock.write_all(
                        b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 7\r\nConnection: close\r\n\r\nloading",
                    )
                    .await
                    .unwrap();
                } else {
                    sock.write_all(
                        b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 13\r\nConnection: close\r\n\r\nLoading model",
                    )
                    .await
                    .unwrap();
                }
            }
            // Retry POST also returns 503 loading (plus health polls may hit listener until deadline).
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let n = sock.read(&mut buf).await.unwrap_or(0);
                if n == 0 {
                    continue;
                }
                let req = String::from_utf8_lossy(&buf[..n]);
                if req.starts_with("POST ") {
                    let _ = sock
                        .write_all(
                            b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 13\r\nConnection: close\r\n\r\nLoading model",
                        )
                        .await;
                    break;
                }
                let _ = sock
                    .write_all(
                        b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 7\r\nConnection: close\r\n\r\nloading",
                    )
                    .await;
            }
        });

        let client = LocalLlmClient::new(AiConfig {
            llm_endpoint: format!("http://{addr}/v1/chat/completions"),
            llm_first_token_timeout_ms: 400,
            llm_timeout_ms: 1_500,
            ..AiConfig::default()
        });
        let cancel = CancellationToken::new();
        let err = client
            .stream_answer(
                &LlmRequest {
                    query: "Explain Kural 1".to_string(),
                    lang: Language::English,
                    age: AgeGroup::Youth,
                    seed_kural: Some(1),
                    grounded_kurals: Vec::new(),
                },
                &cancel,
                None,
            )
            .await
            .unwrap_err();
        let _ = server.await;
        let msg = err.to_string();
        assert!(
            msg.contains("startup_loading") && msg.contains("http_503"),
            "expected startup_loading + http_503, got: {msg}"
        );

        let listener_t = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr_t = listener_t.local_addr().unwrap();
        let server_t = tokio::spawn(async move {
            let (mut sock, _) = listener_t.accept().await.unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await;
            let _ = sock
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                )
                .await;
            tokio::time::sleep(Duration::from_millis(400)).await;
        });
        let client_t = LocalLlmClient::new(AiConfig {
            llm_endpoint: format!("http://{addr_t}/v1/chat/completions"),
            llm_first_token_timeout_ms: 150,
            llm_timeout_ms: 1_000,
            ..AiConfig::default()
        });
        let err_t = client_t
            .stream_answer(
                &LlmRequest {
                    query: "Explain Kural 1".to_string(),
                    lang: Language::English,
                    age: AgeGroup::Youth,
                    seed_kural: Some(1),
                    grounded_kurals: Vec::new(),
                },
                &cancel,
                None,
            )
            .await
            .unwrap_err();
        let _ = server_t.await;
        assert!(
            matches!(
                err_t,
                AiError::Timeout {
                    operation: "llm_ttft",
                    ..
                }
            ),
            "expected llm_ttft timeout, got: {err_t:?}"
        );
    }
}
