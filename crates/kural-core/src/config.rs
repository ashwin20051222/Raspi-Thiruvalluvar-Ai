use crate::CoreError;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const APP_DIR_NAME: &str = "raspi-thiruvalluvar";

#[derive(Debug, Clone)]
struct ConfigEnv {
    kural_config: Option<PathBuf>,
    kural_data_dir: Option<PathBuf>,
    kural_trace_enabled: Option<bool>,
    cwd_config: PathBuf,
    xdg_config_home: Option<PathBuf>,
    home: Option<PathBuf>,
    xdg_data_home: Option<PathBuf>,
    system_share_config: PathBuf,
    opt_config: PathBuf,
    workspace_base: Option<PathBuf>,
    exe_dir: Option<PathBuf>,
}

impl ConfigEnv {
    fn from_process() -> Self {
        let workspace_base = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .ok()
            .filter(|p| p.is_dir());
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf));

        Self {
            kural_config: non_empty_env_path("KURAL_CONFIG"),
            kural_data_dir: non_empty_env_path("KURAL_DATA_DIR"),
            kural_trace_enabled: parse_env_bool("KURAL_TRACE_ENABLED"),
            cwd_config: PathBuf::from("config.toml"),
            xdg_config_home: non_empty_env_path("XDG_CONFIG_HOME")
                .or_else(|| non_empty_env_path("APPDATA")),
            home: non_empty_env_path("HOME").or_else(|| non_empty_env_path("USERPROFILE")),
            xdg_data_home: non_empty_env_path("XDG_DATA_HOME")
                .or_else(|| non_empty_env_path("LOCALAPPDATA")),
            system_share_config: PathBuf::from("/usr/share/raspi-thiruvalluvar/config.toml"),
            opt_config: PathBuf::from("/opt/raspi-thiruvalluvar/config.toml"),
            workspace_base,
            exe_dir,
        }
    }

    fn xdg_config_file(&self) -> Option<PathBuf> {
        let base = self
            .xdg_config_home
            .clone()
            .or_else(|| self.home.as_ref().map(|h| h.join(".config")))?;
        Some(base.join(APP_DIR_NAME).join("config.toml"))
    }

    fn xdg_data_dir(&self) -> PathBuf {
        #[cfg(target_os = "android")]
        if let Some(dir) = self.android_storage_dir() {
            return dir;
        }
        self.xdg_data_home
            .clone()
            .or_else(|| self.home.as_ref().map(|h| h.join(".local").join("share")))
            .unwrap_or_else(|| PathBuf::from("."))
            .join(APP_DIR_NAME)
    }

    #[cfg(any(target_os = "android", test))]
    fn android_storage_dir(&self) -> Option<PathBuf> {
        self.kural_data_dir.clone().or_else(|| {
            self.kural_config
                .as_ref()
                .and_then(|p| p.parent().filter(|d| !d.as_os_str().is_empty()))
                .map(Path::to_path_buf)
        })
    }
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn parse_env_bool(key: &str) -> Option<bool> {
    let val = std::env::var(key).ok()?;
    match val.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn default_config_schema_version() -> String {
    crate::CONFIG_SCHEMA_VERSION.to_string()
}

/// Auto-tuned `(llm_threads, tts_num_threads)` caps keeping total CPU demand within budget.
///
/// On a 4-core Raspberry Pi 4B (`>= 4` CPUs), sets `llama-server` to `3` threads and `sherpa-onnx`
/// TTS to `1` thread (4 threads total — avoids oversubscribing 5 threads on 4 cores); on `<= 2`
/// CPUs, falls back to `(2, 1)`.
#[must_use]
pub const fn auto_tuned_thread_caps(logical_cpus: usize) -> (u16, i32) {
    if logical_cpus <= 2 { (2, 1) } else { (3, 1) }
}

fn parse_schema_version_tuple(version: &str) -> (u32, u32, u32) {
    let mut parts = version.trim().split('.');
    let major = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    let minor = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    let patch = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    (major, minor, patch)
}

/// Top-level offline application configuration loaded from `config.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    #[serde(default = "default_config_schema_version")]
    pub config_schema_version: String,
    pub paths: PathsConfig,
    pub audio: AudioConfig,
    pub age_ai: AgeAiConfig,
    pub ai: AiConfig,
    pub ui: UiConfig,
    pub telemetry: TelemetryConfig,
    pub governance: GovernanceConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            config_schema_version: default_config_schema_version(),
            paths: PathsConfig::default(),
            audio: AudioConfig::default(),
            age_ai: AgeAiConfig::default(),
            ai: AiConfig::default(),
            ui: UiConfig::default(),
            telemetry: TelemetryConfig::default(),
            governance: GovernanceConfig::default(),
        }
    }
}

impl AppConfig {
    /// Load configuration using the precedence order:
    /// 1. Explicit `--config <PATH>` or `KURAL_CONFIG` environment variable
    /// 2. `./config.toml`
    /// 3. `$XDG_CONFIG_HOME/raspi-thiruvalluvar/config.toml` (`~/.config/raspi-thiruvalluvar/config.toml`)
    /// 4. `/usr/share/raspi-thiruvalluvar/config.toml`
    /// 5. `/opt/raspi-thiruvalluvar/config.toml`
    /// 6. Workspace dev fallback or compiled defaults.
    ///
    /// When corpus/models reside in a read-only system directory (or `user_state_db`'s
    /// target directory is not writable by the current user), `paths.user_state_db`
    /// automatically redirects to `$XDG_DATA_HOME/raspi-thiruvalluvar/user_state.db`.
    pub fn load(cli_config: Option<&Path>) -> Result<Self, CoreError> {
        let env = ConfigEnv::from_process();
        Self::load_with_env(cli_config, &env)
    }

    fn load_with_env(cli_config: Option<&Path>, env: &ConfigEnv) -> Result<Self, CoreError> {
        #[cfg(target_os = "android")]
        let fallback_base = env
            .android_storage_dir()
            .or_else(|| env.workspace_base.clone())
            .or_else(|| env.exe_dir.clone())
            .unwrap_or_else(|| PathBuf::from("."));
        #[cfg(not(target_os = "android"))]
        let fallback_base = env
            .workspace_base
            .clone()
            .or_else(|| env.exe_dir.clone())
            .unwrap_or_else(|| PathBuf::from("."));

        let load_explicit = |path: &Path| -> Result<(Self, PathBuf, Option<PathBuf>), CoreError> {
            if !path.is_file() {
                return Err(CoreError::Io {
                    path: path.to_path_buf(),
                    source: std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "explicit config file not found",
                    ),
                });
            }
            let parsed = Self::from_file(path)?;
            let parent = config_base_dir(path, &fallback_base);
            Ok((parsed, parent, Some(path.to_path_buf())))
        };

        let (mut cfg, base_dir, loaded_path) = if let Some(path) = cli_config {
            load_explicit(path)?
        } else if let Some(env_cfg) = env.kural_config.as_deref() {
            load_explicit(env_cfg)?
        } else if cfg!(target_os = "android")
            && let Some(data_cfg) = env
                .kural_data_dir
                .as_ref()
                .map(|d| d.join("config.toml"))
                .filter(|p| p.is_file())
        {
            let parsed = Self::from_file(&data_cfg)?;
            let parent = config_base_dir(&data_cfg, &fallback_base);
            (parsed, parent, Some(data_cfg))
        } else if env.cwd_config.is_file() {
            let parsed = Self::from_file(&env.cwd_config)?;
            let parent = config_base_dir(&env.cwd_config, &fallback_base);
            (parsed, parent, Some(env.cwd_config.clone()))
        } else if let Some(xdg_cfg) = env.xdg_config_file().filter(|p| p.is_file()) {
            let parsed = Self::from_file(&xdg_cfg)?;
            let parent = config_base_dir(&xdg_cfg, &fallback_base);
            (parsed, parent, Some(xdg_cfg))
        } else if env.system_share_config.is_file() {
            let parsed = Self::from_file(&env.system_share_config)?;
            let parent = config_base_dir(&env.system_share_config, &fallback_base);
            (parsed, parent, Some(env.system_share_config.clone()))
        } else if env.opt_config.is_file() {
            let parsed = Self::from_file(&env.opt_config)?;
            let parent = config_base_dir(&env.opt_config, &fallback_base);
            (parsed, parent, Some(env.opt_config.clone()))
        } else if let Some(ws_cfg) = env
            .workspace_base
            .as_ref()
            .map(|b| b.join("config.toml"))
            .filter(|p| p.is_file())
        {
            let parsed = Self::from_file(&ws_cfg)?;
            let parent = config_base_dir(&ws_cfg, &fallback_base);
            (parsed, parent, Some(ws_cfg))
        } else {
            (Self::default(), fallback_base, None)
        };

        if loaded_path.is_some() {
            cfg.migrate_schema_if_needed();
        }
        cfg.resolve_paths(&base_dir);
        #[cfg(target_os = "android")]
        cfg.apply_android_storage_override(env);
        cfg.redirect_user_state_if_readonly(loaded_path.as_deref(), env)?;
        if let Some(trace_override) = env.kural_trace_enabled {
            cfg.telemetry.trace_enabled = trace_override;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Upgrade known regressed defaults from stale `config_schema_version` (`< 5.2.0`) in memory
    /// while preserving `gpio_button_pin`, ALSA device overrides, and any custom user tuning.
    pub fn migrate_schema_if_needed(&mut self) -> Vec<String> {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let old_version = self.config_schema_version.clone();
        let migrated = self.migrate_schema_for_cpus(cpus);
        if !migrated.is_empty() || parse_schema_version_tuple(&old_version) < (5, 2, 0) {
            let summary = if migrated.is_empty() {
                "schema version bumped only; no regressed defaults matched".to_string()
            } else {
                migrated.join(", ")
            };
            eprintln!(
                "[config][warn] Migrated stale config_schema_version '{}' -> '{}' ({summary}); gpio_button_pin={} and custom overrides preserved",
                old_version, self.config_schema_version, self.audio.gpio_button_pin
            );
        }
        migrated
    }

    fn migrate_schema_for_cpus(&mut self, logical_cpus: usize) -> Vec<String> {
        if parse_schema_version_tuple(&self.config_schema_version) >= (5, 2, 0) {
            return Vec::new();
        }
        let mut migrated = Vec::new();
        if (self.audio.vad_threshold - 0.52).abs() < 1e-4 {
            self.audio.vad_threshold = 0.40;
            migrated.push("audio.vad_threshold: 0.52 -> 0.40".to_string());
        }
        if (self.ai.tts_length_scale - 1.02).abs() < 1e-4 {
            self.ai.tts_length_scale = 1.08;
            migrated.push("ai.tts_length_scale: 1.02 -> 1.08".to_string());
        }
        if logical_cpus <= 4 && self.ai.tts_num_threads == 2 {
            self.ai.tts_num_threads = 1;
            migrated.push("ai.tts_num_threads: 2 -> 1".to_string());
        }
        self.config_schema_version = crate::CONFIG_SCHEMA_VERSION.to_string();
        migrated
    }

    #[cfg(any(target_os = "android", test))]
    fn apply_android_storage_override(&mut self, env: &ConfigEnv) {
        let Some(app_dir) = env.android_storage_dir() else {
            return;
        };
        if self.paths.kural_db.starts_with("/usr/share/")
            || self.paths.kural_db.starts_with("/opt/")
            || self.paths.kural_db == Path::new("data/thirukkural.db")
        {
            self.paths.kural_db = app_dir.join("data/thirukkural.db");
        }
        if self.paths.user_state_db.starts_with("/usr/share/")
            || self.paths.user_state_db.starts_with("/opt/")
            || self.paths.user_state_db == Path::new("data/user_state.db")
        {
            self.paths.user_state_db = app_dir.join("data/user_state.db");
        }
        if self.paths.models_dir.starts_with("/usr/share/")
            || self.paths.models_dir.starts_with("/opt/")
            || self.paths.models_dir == Path::new("models")
        {
            self.paths.models_dir = app_dir.join("models");
        }
    }

    fn redirect_user_state_if_readonly(
        &mut self,
        loaded_config_path: Option<&Path>,
        env: &ConfigEnv,
    ) -> Result<(), CoreError> {
        let sys_share_dir = env.system_share_config.parent();
        let opt_dir = env.opt_config.parent();

        let points_to_system_share =
            is_system_share_path(loaded_config_path, sys_share_dir, opt_dir)
                || is_system_share_path(Some(&self.paths.kural_db), sys_share_dir, opt_dir)
                || is_system_share_path(Some(&self.paths.models_dir), sys_share_dir, opt_dir)
                || is_system_share_path(Some(&self.paths.user_state_db), sys_share_dir, opt_dir);

        let needs_redirect =
            points_to_system_share || !user_state_dir_is_writable(&self.paths.user_state_db);

        if needs_redirect {
            let xdg_dir = env.xdg_data_dir();
            fs::create_dir_all(&xdg_dir).map_err(|source| CoreError::Io {
                path: xdg_dir.clone(),
                source,
            })?;
            self.paths.user_state_db = xdg_dir.join("user_state.db");
        }
        if let Some(ref trace_path) = self.telemetry.trace_file
            && is_system_share_path(Some(trace_path), sys_share_dir, opt_dir)
        {
            self.telemetry.trace_file = Some(env.xdg_data_dir().join("rag_traces.jsonl"));
        }
        Ok(())
    }

    fn from_file(path: &Path) -> Result<Self, CoreError> {
        let raw = fs::read_to_string(path).map_err(|source| CoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        toml::from_str(&raw).map_err(|source| CoreError::ConfigParse {
            path: path.to_path_buf(),
            source,
        })
    }

    /// Resolve relative `[paths]`, `[ai]` LLM paths, and `[telemetry]` trace paths against `base_dir`.
    pub fn resolve_paths(&mut self, base_dir: &Path) {
        if self.paths.kural_db.is_relative() {
            self.paths.kural_db = base_dir.join(&self.paths.kural_db);
        }
        if self.paths.user_state_db.is_relative() {
            self.paths.user_state_db = base_dir.join(&self.paths.user_state_db);
        }
        if self.paths.models_dir.is_relative() {
            self.paths.models_dir = base_dir.join(&self.paths.models_dir);
        }
        if let Some(ref mut llm_model) = self.ai.llm_model_path
            && llm_model.is_relative()
        {
            *llm_model = base_dir.join(&*llm_model);
        }
        if let Some(ref mut server_bin) = self.ai.llm_server_bin
            && server_bin.is_relative()
            && server_bin.components().count() > 1
        {
            *server_bin = base_dir.join(&*server_bin);
        }
        if let Some(ref mut trace_path) = self.telemetry.trace_file
            && trace_path.is_relative()
        {
            *trace_path = base_dir.join(&*trace_path);
        }
    }

    /// Return the resolved offline JSONL trace file path (`$XDG_DATA_HOME/raspi-thiruvalluvar/rag_traces.jsonl` by default).
    pub fn resolved_trace_path(&self) -> PathBuf {
        self.telemetry.trace_file.clone().unwrap_or_else(|| {
            ConfigEnv::from_process()
                .xdg_data_dir()
                .join("rag_traces.jsonl")
        })
    }

    /// Validate numerical ranges and enum string invariants.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.config_schema_version.trim().is_empty() {
            return Err(CoreError::ConfigValidation(
                "config_schema_version must be non-empty".into(),
            ));
        }
        if !self.audio.master_volume.is_finite() || !(0.0..=1.0).contains(&self.audio.master_volume)
        {
            return Err(CoreError::ConfigValidation(format!(
                "audio.master_volume ({}) must be finite and in [0.0, 1.0]",
                self.audio.master_volume
            )));
        }
        if !self.audio.vad_threshold.is_finite() || !(0.0..=1.0).contains(&self.audio.vad_threshold)
        {
            return Err(CoreError::ConfigValidation(format!(
                "audio.vad_threshold ({}) must be finite and in [0.0, 1.0]",
                self.audio.vad_threshold
            )));
        }
        if self.audio.earcon_guard_ms == 0
            || self.audio.echo_cooldown_ms == 0
            || self.audio.age_sample_duration_ms == 0
        {
            return Err(CoreError::ConfigValidation(
                "audio.earcon_guard_ms, echo_cooldown_ms, and age_sample_duration_ms must be > 0"
                    .into(),
            ));
        }
        if self.audio.listening_timeout_ms == 0 || self.audio.max_command_duration_ms == 0 {
            return Err(CoreError::ConfigValidation(
                "audio.listening_timeout_ms and audio.max_command_duration_ms must be > 0".into(),
            ));
        }
        if self.audio.voice_loop_max_silence_timeouts < 1 {
            return Err(CoreError::ConfigValidation(
                "audio.voice_loop_max_silence_timeouts must be >= 1".into(),
            ));
        }
        if self.audio.gpio_debounce_ms > 1000 {
            return Err(CoreError::ConfigValidation(format!(
                "audio.gpio_debounce_ms ({}) must be <= 1000",
                self.audio.gpio_debounce_ms
            )));
        }
        if self.audio.gpio_min_hold_ms == 0
            || self.audio.gpio_max_hold_secs == 0
            || self.audio.gpio_max_hold_secs > 300
        {
            return Err(CoreError::ConfigValidation(
                "audio.gpio_min_hold_ms must be > 0 and audio.gpio_max_hold_secs must be in 1..=300"
                    .into(),
            ));
        }
        if self.audio.gpio_min_hold_ms >= self.audio.gpio_max_hold_secs.saturating_mul(1000) {
            return Err(CoreError::ConfigValidation(format!(
                "audio.gpio_min_hold_ms ({}) must be less than audio.gpio_max_hold_secs * 1000",
                self.audio.gpio_min_hold_ms
            )));
        }
        if !self.age_ai.max_clipping_ratio.is_finite()
            || !(0.0..=1.0).contains(&self.age_ai.max_clipping_ratio)
        {
            return Err(CoreError::ConfigValidation(format!(
                "age_ai.max_clipping_ratio ({}) must be in [0.0, 1.0]",
                self.age_ai.max_clipping_ratio
            )));
        }
        if !self.age_ai.low_confidence_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.age_ai.low_confidence_threshold)
        {
            return Err(CoreError::ConfigValidation(format!(
                "age_ai.low_confidence_threshold ({}) must be in [0.0, 1.0]",
                self.age_ai.low_confidence_threshold
            )));
        }
        if !self.age_ai.min_snr_db.is_finite()
            || !self.age_ai.min_rms_level.is_finite()
            || !self.age_ai.f0_offset_hz.is_finite()
            || !self.age_ai.vtl_offset_cm.is_finite()
            || self.age_ai.min_rms_level < 0.0
        {
            return Err(CoreError::ConfigValidation(
                "age_ai calibration fields must be finite with min_rms_level >= 0".into(),
            ));
        }
        if self.ai.onnx_intra_threads < 1 {
            return Err(CoreError::ConfigValidation(format!(
                "ai.onnx_intra_threads ({}) must be >= 1",
                self.ai.onnx_intra_threads
            )));
        }
        if self.ai.stt_timeout_ms == 0
            || self.ai.tts_timeout_ms == 0
            || self.ai.inference_timeout_ms == 0
        {
            return Err(CoreError::ConfigValidation(
                "ai.stt_timeout_ms, ai.tts_timeout_ms, and ai.inference_timeout_ms must be > 0"
                    .into(),
            ));
        }
        for (name, v) in [
            (
                "ai.min_vec_candidate_cosine",
                self.ai.min_vec_candidate_cosine,
            ),
            ("ai.oos_min_vector_cosine", self.ai.oos_min_vector_cosine),
            ("ai.kb_min_vector_cosine", self.ai.kb_min_vector_cosine),
        ] {
            if !v.is_finite() || !(-1.0..=1.0).contains(&v) {
                return Err(CoreError::ConfigValidation(format!(
                    "{name} ({v}) must be finite and in [-1.0, 1.0]"
                )));
            }
        }
        if !self.ai.oos_min_rrf_score.is_finite()
            || self.ai.oos_min_rrf_score < 0.0
            || !self.ai.kb_min_rrf_score.is_finite()
            || self.ai.kb_min_rrf_score < 0.0
        {
            return Err(CoreError::ConfigValidation(
                "ai RRF thresholds must be finite and >= 0.0".into(),
            ));
        }
        if self.ai.reranker_top_k < 1 {
            return Err(CoreError::ConfigValidation(format!(
                "ai.reranker_top_k ({}) must be >= 1",
                self.ai.reranker_top_k
            )));
        }
        if !self.ai.reranker_blend_alpha.is_finite()
            || !(0.0..=1.0).contains(&self.ai.reranker_blend_alpha)
        {
            return Err(CoreError::ConfigValidation(format!(
                "ai.reranker_blend_alpha ({}) must be finite and in [0.0, 1.0]",
                self.ai.reranker_blend_alpha
            )));
        }
        if !self.ai.reranker_min_score.is_finite() {
            return Err(CoreError::ConfigValidation(format!(
                "ai.reranker_min_score ({}) must be finite",
                self.ai.reranker_min_score
            )));
        }
        if self.ai.llm_endpoint.trim().is_empty() || self.ai.llm_model_name.trim().is_empty() {
            return Err(CoreError::ConfigValidation(
                "ai.llm_endpoint and ai.llm_model_name must be non-empty".into(),
            ));
        }
        if self.ai.llm_threads < 1 {
            return Err(CoreError::ConfigValidation(format!(
                "ai.llm_threads ({}) must be >= 1",
                self.ai.llm_threads
            )));
        }
        if !(512..=8192).contains(&self.ai.llm_ctx_size) {
            return Err(CoreError::ConfigValidation(format!(
                "ai.llm_ctx_size ({}) must be in [512, 8192]",
                self.ai.llm_ctx_size
            )));
        }
        if !(16..=2048).contains(&self.ai.llm_max_tokens) {
            return Err(CoreError::ConfigValidation(format!(
                "ai.llm_max_tokens ({}) must be in [16, 2048]",
                self.ai.llm_max_tokens
            )));
        }
        if !self.ai.llm_temperature.is_finite() || !(0.0..=2.0).contains(&self.ai.llm_temperature) {
            return Err(CoreError::ConfigValidation(format!(
                "ai.llm_temperature ({}) must be finite and in [0.0, 2.0]",
                self.ai.llm_temperature
            )));
        }
        if self.ai.llm_timeout_ms == 0 || self.ai.llm_first_token_timeout_ms == 0 {
            return Err(CoreError::ConfigValidation(
                "ai.llm_timeout_ms and ai.llm_first_token_timeout_ms must be > 0".into(),
            ));
        }
        if !self.ai.tts_noise_scale.is_finite() || !(0.05..=2.0).contains(&self.ai.tts_noise_scale)
        {
            return Err(CoreError::ConfigValidation(format!(
                "ai.tts_noise_scale ({}) must be finite and in [0.05, 2.0]",
                self.ai.tts_noise_scale
            )));
        }
        if !self.ai.tts_noise_scale_w.is_finite()
            || !(0.05..=2.0).contains(&self.ai.tts_noise_scale_w)
        {
            return Err(CoreError::ConfigValidation(format!(
                "ai.tts_noise_scale_w ({}) must be finite and in [0.05, 2.0]",
                self.ai.tts_noise_scale_w
            )));
        }
        if !self.ai.tts_length_scale.is_finite() || !(0.5..=2.0).contains(&self.ai.tts_length_scale)
        {
            return Err(CoreError::ConfigValidation(format!(
                "ai.tts_length_scale ({}) must be finite and in [0.5, 2.0]",
                self.ai.tts_length_scale
            )));
        }
        if !(1..=8).contains(&self.ai.tts_num_threads) {
            return Err(CoreError::ConfigValidation(format!(
                "ai.tts_num_threads ({}) must be in [1, 8]",
                self.ai.tts_num_threads
            )));
        }
        if !matches!(
            self.ui.viewport_mode.as_str(),
            "desktop" | "pi_preview" | "pi7_preview" | "pi7_hd_preview" | "kiosk"
        ) {
            return Err(CoreError::ConfigValidation(format!(
                "ui.viewport_mode '{}' must be one of desktop | pi_preview | pi7_preview | pi7_hd_preview | kiosk",
                self.ui.viewport_mode
            )));
        }
        if self.telemetry.trace_max_bytes == 0 {
            return Err(CoreError::ConfigValidation(
                "telemetry.trace_max_bytes must be > 0".into(),
            ));
        }
        if self.governance.kids_max_sentence_words == 0
            || self.governance.kids_max_meaning_chars == 0
        {
            return Err(CoreError::ConfigValidation(
                "governance.kids_max_sentence_words and kids_max_meaning_chars must be > 0".into(),
            ));
        }
        Ok(())
    }
}

fn is_system_share_path(
    path: Option<&Path>,
    sys_share_dir: Option<&Path>,
    opt_dir: Option<&Path>,
) -> bool {
    let Some(p) = path else {
        return false;
    };
    if p.starts_with("/usr/share/")
        || p.starts_with("/usr/local/share/")
        || p.starts_with("/opt/")
        || p == Path::new("/usr/share")
        || p == Path::new("/opt")
    {
        return true;
    }
    if let Some(sys) = sys_share_dir
        && p.starts_with(sys)
    {
        return true;
    }
    if let Some(opt) = opt_dir
        && p.starts_with(opt)
    {
        return true;
    }
    false
}

fn user_state_dir_is_writable(db_path: &Path) -> bool {
    let target_dir = db_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    // Find the nearest existing ancestor directory and verify actual write access.
    let mut probe_dir = target_dir;
    while !probe_dir.exists() {
        let Some(parent) = probe_dir.parent().filter(|p| !p.as_os_str().is_empty()) else {
            probe_dir = Path::new(".");
            break;
        };
        probe_dir = parent;
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let probe = probe_dir.join(format!(".kural_write_probe_{}_{nanos}", std::process::id()));
    match OpenOptions::new().write(true).create_new(true).open(&probe) {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn config_base_dir(config_path: &Path, fallback: &Path) -> PathBuf {
    let abs = if config_path.is_absolute() {
        config_path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(config_path))
            .unwrap_or_else(|_| fallback.join(config_path))
    };
    abs.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| fallback.to_path_buf())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PathsConfig {
    pub kural_db: PathBuf,
    pub user_state_db: PathBuf,
    pub models_dir: PathBuf,
}

impl Default for PathsConfig {
    fn default() -> Self {
        Self {
            kural_db: PathBuf::from("data/thirukkural.db"),
            user_state_db: PathBuf::from("data/user_state.db"),
            models_dir: PathBuf::from("models"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioConfig {
    pub input_device: String,
    pub output_device: String,
    pub master_volume: f32,
    pub earcon_guard_ms: u32,
    pub echo_cooldown_ms: u32,
    pub listening_timeout_ms: u32,
    pub max_command_duration_ms: u32,
    pub age_sample_duration_ms: u32,
    pub vad_threshold: f32,
    pub aec_enabled: bool,
    pub mic_to_listen_guard_ms: u64,
    pub voice_loop_max_silence_timeouts: u8,
    /// Enable the optional Raspberry Pi hardware push button that starts microphone capture.
    ///
    /// Safe to leave `true` everywhere: it silently no-ops on machines without a Raspberry Pi
    /// GPIO header chip, or when `/dev/gpiochip*` is not accessible.
    pub gpio_button_enabled: bool,
    /// BCM GPIO number of the push button (default `26` = physical Pin 37), wired active-low
    /// between this GPIO and GND (Pin 39) with the Pi's internal pull-up enabled.
    pub gpio_button_pin: u16,
    /// Symmetric contact-bounce settle period (ms) for GPIO push-to-talk press and release edges.
    pub gpio_debounce_ms: u64,
    /// Minimum physical hold duration (ms) required to submit a push-to-talk capture (shorter taps discard silently).
    pub gpio_min_hold_ms: u64,
    /// Maximum safety hold cap (seconds) while the physical button stays pressed.
    pub gpio_max_hold_secs: u64,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            input_device: "default".to_string(),
            output_device: "default".to_string(),
            master_volume: 0.85,
            earcon_guard_ms: 220,
            echo_cooldown_ms: 250,
            listening_timeout_ms: 7000,
            max_command_duration_ms: 9000,
            age_sample_duration_ms: 3200,
            vad_threshold: 0.40,
            aec_enabled: false,
            mic_to_listen_guard_ms: 400,
            voice_loop_max_silence_timeouts: 2,
            gpio_button_enabled: true,
            gpio_button_pin: 26,
            gpio_debounce_ms: 40,
            gpio_min_hold_ms: 250,
            gpio_max_hold_secs: 30,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AgeAiConfig {
    pub min_voiced_ms: u32,
    pub min_snr_db: f32,
    pub max_clipping_ratio: f32,
    pub min_rms_level: f32,
    pub low_confidence_threshold: f32,
    pub f0_offset_hz: f32,
    pub vtl_offset_cm: f32,
}

impl Default for AgeAiConfig {
    fn default() -> Self {
        Self {
            min_voiced_ms: 1200,
            min_snr_db: 8.0,
            max_clipping_ratio: 0.02,
            min_rms_level: 0.010,
            low_confidence_threshold: 0.70,
            f0_offset_hz: 0.0,
            vtl_offset_cm: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AiConfig {
    pub onnx_intra_threads: i32,
    pub onnx_allow_spinning: bool,
    pub min_vec_candidate_cosine: f32,
    pub oos_min_vector_cosine: f32,
    pub oos_min_rrf_score: f32,
    pub kb_min_vector_cosine: f32,
    pub kb_min_rrf_score: f32,
    pub tts_cache_max_entries: usize,
    pub tts_cache_max_bytes: usize,
    pub stt_timeout_ms: u64,
    pub tts_timeout_ms: u64,
    pub inference_timeout_ms: u64,
    pub reranker_enabled: bool,
    pub reranker_top_k: usize,
    pub reranker_blend_alpha: f32,
    pub reranker_min_score: f32,
    pub llm_endpoint: String,
    pub llm_model_name: String,
    pub llm_model_path: Option<PathBuf>,
    pub llm_server_bin: Option<PathBuf>,
    pub llm_auto_spawn: bool,
    pub llm_threads: u16,
    pub llm_ctx_size: u32,
    pub llm_max_tokens: u32,
    pub llm_temperature: f32,
    pub llm_timeout_ms: u64,
    pub llm_first_token_timeout_ms: u64,
    pub tts_noise_scale: f32,
    pub tts_noise_scale_w: f32,
    pub tts_length_scale: f32,
    pub tts_num_threads: i32,
}

impl Default for AiConfig {
    fn default() -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let (llm_threads, tts_num_threads) = auto_tuned_thread_caps(cpus);
        Self {
            onnx_intra_threads: 2,
            onnx_allow_spinning: false,
            min_vec_candidate_cosine: 0.25,
            oos_min_vector_cosine: 0.36,
            oos_min_rrf_score: 0.022,
            kb_min_vector_cosine: 0.42,
            kb_min_rrf_score: 0.025,
            tts_cache_max_entries: 16,
            tts_cache_max_bytes: 16_777_216,
            stt_timeout_ms: 8_000,
            tts_timeout_ms: 45_000,
            inference_timeout_ms: 5_000,
            reranker_enabled: true,
            reranker_top_k: 15,
            reranker_blend_alpha: 0.65,
            reranker_min_score: 0.0,
            llm_endpoint: "http://127.0.0.1:8081/v1/chat/completions".to_string(),
            llm_model_name: "Qwen3.5-2B-Q4_K_M".to_string(),
            llm_model_path: None,
            llm_server_bin: None,
            llm_auto_spawn: true,
            llm_threads,
            llm_ctx_size: 1024,
            llm_max_tokens: 200,
            llm_temperature: 0.4,
            llm_timeout_ms: 75_000,
            llm_first_token_timeout_ms: 30_000,
            tts_noise_scale: 0.62,
            tts_noise_scale_w: 0.78,
            tts_length_scale: 1.08,
            tts_num_threads,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiConfig {
    pub viewport_mode: String,
    pub toast_duration_ms: u64,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            viewport_mode: "desktop".to_string(),
            toast_duration_ms: 4500,
        }
    }
}

/// Offline RAG trace sink configuration (`$XDG_DATA_HOME/raspi-thiruvalluvar/rag_traces.jsonl`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TelemetryConfig {
    pub trace_enabled: bool,
    pub trace_file: Option<PathBuf>,
    pub trace_max_bytes: u64,
    pub trace_max_rotated: u8,
    pub scrub_pii: bool,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            trace_enabled: false,
            trace_file: None,
            trace_max_bytes: 5 * 1024 * 1024,
            trace_max_rotated: 3,
            scrub_pii: true,
        }
    }
}

/// Startup artifact manifest and sentence-level governance configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GovernanceConfig {
    pub verify_manifest_on_startup: bool,
    pub strict_manifest: bool,
    pub sentence_governance_enabled: bool,
    pub kids_max_sentence_words: usize,
    pub kids_max_meaning_chars: usize,
    pub adult_preserve_verbatim: bool,
}

impl Default for GovernanceConfig {
    fn default() -> Self {
        Self {
            verify_manifest_on_startup: true,
            strict_manifest: false,
            sentence_governance_enabled: true,
            kids_max_sentence_words: 22,
            kids_max_meaning_chars: 240,
            adult_preserve_verbatim: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn default_config_validates_cleanly() {
        let cfg = AppConfig::default();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.ai.tts_cache_max_bytes, 16_777_216);
        assert_eq!(cfg.audio.earcon_guard_ms, 220);
    }

    #[test]
    fn gpio_button_defaults_and_overrides_keep_existing_configs_working() {
        let defaults = AudioConfig::default();
        assert!(defaults.gpio_button_enabled);
        assert_eq!(defaults.gpio_button_pin, 26);
        assert_eq!(defaults.gpio_debounce_ms, 40);
        assert_eq!(defaults.gpio_min_hold_ms, 250);
        assert_eq!(defaults.gpio_max_hold_secs, 30);

        // A pre-existing `[audio]` section without any gpio keys still parses with defaults.
        let legacy: AppConfig = toml::from_str("[audio]\nmaster_volume = 0.5\n").expect("legacy");
        assert!(legacy.audio.gpio_button_enabled);
        assert_eq!(legacy.audio.gpio_button_pin, 26);
        assert_eq!(legacy.audio.gpio_debounce_ms, 40);
        assert_eq!(legacy.audio.gpio_min_hold_ms, 250);
        assert_eq!(legacy.audio.gpio_max_hold_secs, 30);
        assert!(legacy.validate().is_ok());

        let custom: AppConfig = toml::from_str(
            "[audio]\ngpio_button_enabled = false\ngpio_button_pin = 27\ngpio_debounce_ms = 55\ngpio_min_hold_ms = 300\ngpio_max_hold_secs = 20\n",
        )
        .expect("custom");
        assert!(!custom.audio.gpio_button_enabled);
        assert_eq!(custom.audio.gpio_button_pin, 27);
        assert_eq!(custom.audio.gpio_debounce_ms, 55);
        assert_eq!(custom.audio.gpio_min_hold_ms, 300);
        assert_eq!(custom.audio.gpio_max_hold_secs, 20);
        assert!(custom.validate().is_ok());

        let invalid_cap: AppConfig =
            toml::from_str("[audio]\ngpio_max_hold_secs = 600\n").expect("invalid_cap");
        assert!(matches!(
            invalid_cap.validate(),
            Err(CoreError::ConfigValidation(_))
        ));
        let invalid_hold: AppConfig =
            toml::from_str("[audio]\ngpio_min_hold_ms = 5000\ngpio_max_hold_secs = 3\n")
                .expect("invalid_hold");
        assert!(matches!(
            invalid_hold.validate(),
            Err(CoreError::ConfigValidation(_))
        ));
    }

    #[test]
    fn load_resolves_relative_paths_and_rejects_invalid_bounds() {
        let dir = TempDir::new().expect("tempdir");
        let cfg_path = dir.path().join("custom.toml");
        fs::write(
            &cfg_path,
            "[paths]\nkural_db = \"db/k.db\"\n[audio]\nmaster_volume = 0.6\n",
        )
        .expect("write cfg");

        let cfg = AppConfig::load(Some(&cfg_path)).expect("load config");
        assert_eq!(cfg.paths.kural_db, dir.path().join("db/k.db"));
        assert!((cfg.audio.master_volume - 0.6).abs() < 1e-6);

        let bad_path = dir.path().join("bad.toml");
        fs::write(&bad_path, "[audio]\nmaster_volume = 1.5\n").expect("write bad cfg");
        let err = AppConfig::load(Some(&bad_path)).unwrap_err();
        assert!(matches!(err, CoreError::ConfigValidation(_)));
    }

    #[test]
    fn config_precedence_checks_cli_kural_env_cwd_xdg_usr_share_and_opt() {
        let root = TempDir::new().expect("tempdir");
        let cwd_dir = root.path().join("cwd");
        let xdg_cfg = root.path().join("xdg_cfg");
        let home = root.path().join("home");
        let usr_dir = root.path().join("usr_share_app");
        let opt_dir = root.path().join("opt_app");
        let cli_cfg = root.path().join("cli.toml");
        let env_cfg = root.path().join("env.toml");

        for d in [
            &cwd_dir,
            &xdg_cfg.join("raspi-thiruvalluvar"),
            &home.join(".config/raspi-thiruvalluvar"),
            &usr_dir,
            &opt_dir,
        ] {
            fs::create_dir_all(d).expect("mkdir");
        }

        fs::write(&cli_cfg, "[audio]\nmaster_volume = 0.11\n").unwrap();
        fs::write(&env_cfg, "[audio]\nmaster_volume = 0.22\n").unwrap();
        let cwd_toml = cwd_dir.join("config.toml");
        fs::write(&cwd_toml, "[audio]\nmaster_volume = 0.33\n").unwrap();
        let xdg_toml = xdg_cfg.join("raspi-thiruvalluvar/config.toml");
        fs::write(&xdg_toml, "[audio]\nmaster_volume = 0.44\n").unwrap();
        let home_xdg_toml = home.join(".config/raspi-thiruvalluvar/config.toml");
        fs::write(&home_xdg_toml, "[audio]\nmaster_volume = 0.45\n").unwrap();
        let usr_toml = usr_dir.join("config.toml");
        fs::write(&usr_toml, "[audio]\nmaster_volume = 0.55\n").unwrap();
        let opt_toml = opt_dir.join("config.toml");
        fs::write(&opt_toml, "[audio]\nmaster_volume = 0.66\n").unwrap();

        let base_env = ConfigEnv {
            kural_config: Some(env_cfg.clone()),
            kural_data_dir: None,
            cwd_config: cwd_toml.clone(),
            xdg_config_home: Some(xdg_cfg.clone()),
            home: Some(home.clone()),
            xdg_data_home: Some(root.path().join("xdg_data")),
            system_share_config: usr_toml.clone(),
            opt_config: opt_toml.clone(),
            workspace_base: None,
            exe_dir: None,
            kural_trace_enabled: None,
        };

        // 1. CLI --config beats KURAL_CONFIG & everything else
        let c1 = AppConfig::load_with_env(Some(&cli_cfg), &base_env).unwrap();
        assert!((c1.audio.master_volume - 0.11).abs() < 1e-6);

        // 2. KURAL_CONFIG beats ./config.toml
        let c2 = AppConfig::load_with_env(None, &base_env).unwrap();
        assert!((c2.audio.master_volume - 0.22).abs() < 1e-6);

        // 3. ./config.toml beats XDG
        let mut e3 = base_env.clone();
        e3.kural_config = None;
        let c3 = AppConfig::load_with_env(None, &e3).unwrap();
        assert!((c3.audio.master_volume - 0.33).abs() < 1e-6);

        // 4. $XDG_CONFIG_HOME/raspi-thiruvalluvar/config.toml beats ~/.config and /usr/share
        let mut e4 = e3.clone();
        e4.cwd_config = root.path().join("missing/config.toml");
        let c4 = AppConfig::load_with_env(None, &e4).unwrap();
        assert!((c4.audio.master_volume - 0.44).abs() < 1e-6);

        // 5. ~/.config/raspi-thiruvalluvar/config.toml fallback when XDG_CONFIG_HOME is unset
        let mut e5 = e4.clone();
        e5.xdg_config_home = None;
        let c5 = AppConfig::load_with_env(None, &e5).unwrap();
        assert!((c5.audio.master_volume - 0.45).abs() < 1e-6);

        // 6. /usr/share/raspi-thiruvalluvar/config.toml beats /opt
        let mut e6 = e5.clone();
        fs::remove_file(&home_xdg_toml).unwrap();
        let c6 = AppConfig::load_with_env(None, &e6).unwrap();
        assert!((c6.audio.master_volume - 0.55).abs() < 1e-6);

        // 7. /opt/raspi-thiruvalluvar/config.toml fallback when /usr/share missing
        fs::remove_file(&usr_toml).unwrap();
        let c7 = AppConfig::load_with_env(None, &e6).unwrap();
        assert!((c7.audio.master_volume - 0.66).abs() < 1e-6);
        e6.home = None;
        let _ = e6;
    }

    #[test]
    fn system_share_and_readonly_dir_redirect_user_state_to_xdg_data_home() {
        let root = TempDir::new().expect("tempdir");
        let fake_home = root.path().join("fake_home");
        fs::create_dir_all(&fake_home).unwrap();

        // Case A: Config pointing to /usr/share/raspi-thiruvalluvar/ (like config.package.toml)
        let pkg_cfg = root.path().join("config.package.toml");
        fs::write(
            &pkg_cfg,
            "[paths]\nkural_db = \"/usr/share/raspi-thiruvalluvar/data/thirukkural.db\"\n\
             user_state_db = \"data/user_state.db\"\n\
             models_dir = \"/usr/share/raspi-thiruvalluvar/models\"\n",
        )
        .unwrap();

        let env = ConfigEnv {
            kural_config: None,
            kural_data_dir: None,
            cwd_config: root.path().join("none.toml"),
            xdg_config_home: None,
            home: Some(fake_home.clone()),
            xdg_data_home: None,
            system_share_config: PathBuf::from("/usr/share/raspi-thiruvalluvar/config.toml"),
            opt_config: PathBuf::from("/opt/raspi-thiruvalluvar/config.toml"),
            workspace_base: None,
            exe_dir: None,
            kural_trace_enabled: None,
        };

        let loaded = AppConfig::load_with_env(Some(&pkg_cfg), &env).expect("pkg cfg loads");
        let expected_state = fake_home.join(".local/share/raspi-thiruvalluvar/user_state.db");
        assert_eq!(loaded.paths.user_state_db, expected_state);
        assert!(expected_state.parent().unwrap().is_dir());

        // Case B: Custom read-only 0o555 directory redirects to XDG_DATA_HOME when set
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let ro_dir = root.path().join("ro_bundle");
            let ro_data = ro_dir.join("data");
            fs::create_dir_all(&ro_data).unwrap();
            let ro_cfg = ro_dir.join("config.toml");
            fs::write(
                &ro_cfg,
                "[paths]\nkural_db = \"data/k.db\"\nuser_state_db = \"data/user_state.db\"\n",
            )
            .unwrap();
            fs::set_permissions(&ro_data, fs::Permissions::from_mode(0o555)).unwrap();

            let xdg_data = root.path().join("custom_xdg_data");
            let mut env_ro = env;
            env_ro.xdg_data_home = Some(xdg_data.clone());
            let loaded_ro = AppConfig::load_with_env(Some(&ro_cfg), &env_ro).expect("ro loads");
            assert_eq!(
                loaded_ro.paths.user_state_db,
                xdg_data.join("raspi-thiruvalluvar/user_state.db")
            );
            // Restore perms so TempDir cleanup succeeds
            fs::set_permissions(&ro_data, fs::Permissions::from_mode(0o755)).unwrap();
        }
    }

    #[test]
    fn reranker_config_defaults_backward_compat_and_bounds() {
        let defaults = AiConfig::default();
        assert!(defaults.reranker_enabled);
        assert_eq!(defaults.reranker_top_k, 15);
        assert!((defaults.reranker_blend_alpha - 0.65).abs() < 1e-6);
        assert!((defaults.reranker_min_score - 0.0).abs() < 1e-6);

        // Existing [ai] TOML without reranker keys must still parse cleanly with defaults.
        let legacy: AppConfig =
            toml::from_str("[ai]\nonnx_intra_threads = 2\n").expect("legacy ai config");
        assert_eq!(legacy.ai.onnx_intra_threads, 2);
        assert!(legacy.ai.reranker_enabled);
        assert_eq!(legacy.ai.reranker_top_k, 15);
        assert!((legacy.ai.reranker_blend_alpha - 0.65).abs() < 1e-6);
        assert!((legacy.ai.reranker_min_score - 0.0).abs() < 1e-6);
        assert!(legacy.validate().is_ok());

        let custom: AppConfig = toml::from_str(
            "[ai]\nreranker_enabled = false\nreranker_top_k = 1\nreranker_blend_alpha = 0.8\nreranker_min_score = -0.25\n",
        )
        .expect("custom reranker config");
        assert!(!custom.ai.reranker_enabled);
        assert_eq!(custom.ai.reranker_top_k, 1);
        assert!((custom.ai.reranker_blend_alpha - 0.8).abs() < 1e-6);
        assert!((custom.ai.reranker_min_score + 0.25).abs() < 1e-6);
        assert!(custom.validate().is_ok());

        let mut bad_top_k = AppConfig::default();
        bad_top_k.ai.reranker_top_k = 0;
        assert!(matches!(
            bad_top_k.validate(),
            Err(CoreError::ConfigValidation(_))
        ));

        for bad_alpha in [-0.01_f32, 1.01_f32, f32::NAN] {
            let mut bad_cfg = AppConfig::default();
            bad_cfg.ai.reranker_blend_alpha = bad_alpha;
            assert!(matches!(
                bad_cfg.validate(),
                Err(CoreError::ConfigValidation(_))
            ));
        }

        let mut bad_min = AppConfig::default();
        bad_min.ai.reranker_min_score = f32::INFINITY;
        assert!(matches!(
            bad_min.validate(),
            Err(CoreError::ConfigValidation(_))
        ));
    }

    #[test]
    fn llm_config_defaults_backward_compat_and_bounds() {
        let defaults = AiConfig::default();
        assert_eq!(
            defaults.llm_endpoint,
            "http://127.0.0.1:8081/v1/chat/completions"
        );
        assert_eq!(defaults.llm_model_name, "Qwen3.5-2B-Q4_K_M");
        assert!(defaults.llm_auto_spawn);
        assert_eq!(defaults.llm_threads, 3);
        assert_eq!(defaults.llm_ctx_size, 1024);
        assert_eq!(defaults.llm_max_tokens, 200);
        assert_eq!(defaults.llm_timeout_ms, 75_000);
        assert_eq!(defaults.llm_first_token_timeout_ms, 30_000);
        assert_eq!(defaults.tts_cache_max_entries, 16);
        assert!((defaults.llm_temperature - 0.4).abs() < 1e-6);

        let dir = TempDir::new().expect("tempdir");
        let cfg_path = dir.path().join("llm.toml");
        fs::write(
            &cfg_path,
            "[ai]\nllm_model_path = \"models/llm/Qwen3.5-2B-Q4_K_M.gguf\"\nllm_server_bin = \"bin/llama-server\"\n",
        )
        .expect("write cfg");
        let loaded = AppConfig::load(Some(&cfg_path)).expect("load llm config");
        assert_eq!(
            loaded.ai.llm_model_path,
            Some(dir.path().join("models/llm/Qwen3.5-2B-Q4_K_M.gguf"))
        );
        assert_eq!(
            loaded.ai.llm_server_bin,
            Some(dir.path().join("bin/llama-server"))
        );

        let mut bad_ctx = AppConfig::default();
        bad_ctx.ai.llm_ctx_size = 128;
        assert!(matches!(
            bad_ctx.validate(),
            Err(CoreError::ConfigValidation(_))
        ));

        let mut bad_temp = AppConfig::default();
        bad_temp.ai.llm_temperature = f32::NAN;
        assert!(matches!(
            bad_temp.validate(),
            Err(CoreError::ConfigValidation(_))
        ));
    }

    #[test]
    fn tts_tuning_defaults_and_bounds() {
        let defaults = AiConfig::default();
        assert!((defaults.tts_noise_scale - 0.62).abs() < 1e-6);
        assert!((defaults.tts_noise_scale_w - 0.78).abs() < 1e-6);
        assert!((defaults.tts_length_scale - 1.08).abs() < 1e-6);
        assert_eq!(defaults.onnx_intra_threads, 2);
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        assert_eq!(defaults.tts_num_threads, auto_tuned_thread_caps(cpus).1);
        assert!((AudioConfig::default().vad_threshold - 0.40).abs() < 1e-6);

        let legacy: AppConfig =
            toml::from_str("[ai]\nonnx_intra_threads = 1\n").expect("legacy ai config");
        assert!((legacy.ai.tts_noise_scale - 0.62).abs() < 1e-6);
        assert!((legacy.ai.tts_noise_scale_w - 0.78).abs() < 1e-6);
        assert!((legacy.ai.tts_length_scale - 1.08).abs() < 1e-6);
        assert_eq!(legacy.ai.tts_num_threads, auto_tuned_thread_caps(cpus).1);
        assert_eq!(legacy.config_schema_version, crate::CONFIG_SCHEMA_VERSION);
        assert_eq!(auto_tuned_thread_caps(2), (2, 1));
        assert_eq!(auto_tuned_thread_caps(4), (3, 1));
        assert_eq!(auto_tuned_thread_caps(8), (3, 1));
        assert!(legacy.validate().is_ok());

        // Verify Android storage override avoids read-only /usr/share and ./ fallbacks.
        let mut android_cfg = AppConfig::default();
        android_cfg.paths.kural_db =
            PathBuf::from("/usr/share/raspi-thiruvalluvar/data/thirukkural.db");
        android_cfg.paths.models_dir = PathBuf::from("/usr/share/raspi-thiruvalluvar/models");
        android_cfg.paths.user_state_db = PathBuf::from("data/user_state.db");
        let android_env = ConfigEnv {
            kural_config: None,
            kural_data_dir: Some(PathBuf::from("/data/user/0/org.kural/files")),
            kural_trace_enabled: None,
            cwd_config: PathBuf::from("config.toml"),
            xdg_config_home: None,
            home: None,
            xdg_data_home: None,
            system_share_config: PathBuf::from("/usr/share/raspi-thiruvalluvar/config.toml"),
            opt_config: PathBuf::from("/opt/raspi-thiruvalluvar/config.toml"),
            workspace_base: None,
            exe_dir: None,
        };
        android_cfg.apply_android_storage_override(&android_env);
        assert_eq!(
            android_cfg.paths.kural_db,
            PathBuf::from("/data/user/0/org.kural/files/data/thirukkural.db")
        );
        assert_eq!(
            android_cfg.paths.models_dir,
            PathBuf::from("/data/user/0/org.kural/files/models")
        );
        assert_eq!(
            android_cfg.paths.user_state_db,
            PathBuf::from("/data/user/0/org.kural/files/data/user_state.db")
        );

        for bad_ns in [0.01_f32, 2.5_f32, f32::NAN] {
            let mut bad = AppConfig::default();
            bad.ai.tts_noise_scale = bad_ns;
            assert!(matches!(
                bad.validate(),
                Err(CoreError::ConfigValidation(_))
            ));
        }
        for bad_nw in [0.01_f32, 2.5_f32, f32::INFINITY] {
            let mut bad = AppConfig::default();
            bad.ai.tts_noise_scale_w = bad_nw;
            assert!(matches!(
                bad.validate(),
                Err(CoreError::ConfigValidation(_))
            ));
        }
        for bad_len in [0.3_f32, 2.5_f32, f32::NAN] {
            let mut bad = AppConfig::default();
            bad.ai.tts_length_scale = bad_len;
            assert!(matches!(
                bad.validate(),
                Err(CoreError::ConfigValidation(_))
            ));
        }
        for bad_threads in [0, 9] {
            let mut bad = AppConfig::default();
            bad.ai.tts_num_threads = bad_threads;
            assert!(matches!(
                bad.validate(),
                Err(CoreError::ConfigValidation(_))
            ));
        }
    }

    #[test]
    fn schema_migration_updates_regressed_510_defaults_and_preserves_custom_values() {
        // Stale 5.1.0 config with regressed defaults on a 4-core Pi migrates cleanly.
        let mut stale_pi: AppConfig = toml::from_str(
            r#"config_schema_version = "5.1.0"
[audio]
input_device = "plughw:1,0"
output_device = "plughw:0,0"
vad_threshold = 0.52
gpio_button_pin = 26
[ai]
tts_length_scale = 1.02
tts_num_threads = 2
"#,
        )
        .expect("parse stale 5.1.0");
        let changed = stale_pi.migrate_schema_for_cpus(4);
        assert_eq!(stale_pi.config_schema_version, "5.2.0");
        assert!((stale_pi.audio.vad_threshold - 0.40).abs() < 1e-6);
        assert!((stale_pi.ai.tts_length_scale - 1.08).abs() < 1e-6);
        assert_eq!(stale_pi.ai.tts_num_threads, 1);
        assert_eq!(stale_pi.audio.gpio_button_pin, 26);
        assert_eq!(stale_pi.audio.input_device, "plughw:1,0");
        assert_eq!(stale_pi.audio.output_device, "plughw:0,0");
        assert_eq!(changed.len(), 3);
        assert!(stale_pi.validate().is_ok());

        // Custom user values on a stale 5.0.0 config must NOT be overwritten.
        let mut custom: AppConfig = toml::from_str(
            r#"config_schema_version = "5.0.0"
[audio]
vad_threshold = 0.35
gpio_button_pin = 26
[ai]
tts_length_scale = 1.15
tts_num_threads = 3
"#,
        )
        .expect("parse custom 5.0.0");
        let custom_changed = custom.migrate_schema_for_cpus(4);
        assert_eq!(custom.config_schema_version, "5.2.0");
        assert!(custom_changed.is_empty());
        assert!((custom.audio.vad_threshold - 0.35).abs() < 1e-6);
        assert!((custom.ai.tts_length_scale - 1.15).abs() < 1e-6);
        assert_eq!(custom.ai.tts_num_threads, 3);
        assert_eq!(custom.audio.gpio_button_pin, 26);

        // On >4 cores, tts_num_threads = 2 is left untouched.
        let mut desktop: AppConfig = toml::from_str(
            r#"config_schema_version = "5.1.0"
[audio]
vad_threshold = 0.52
[ai]
tts_length_scale = 1.02
tts_num_threads = 2
"#,
        )
        .expect("parse desktop 5.1.0");
        let desktop_changed = desktop.migrate_schema_for_cpus(8);
        assert_eq!(desktop.ai.tts_num_threads, 2);
        assert!((desktop.audio.vad_threshold - 0.40).abs() < 1e-6);
        assert!((desktop.ai.tts_length_scale - 1.08).abs() < 1e-6);
        assert_eq!(desktop_changed.len(), 2);

        // End-to-end AppConfig::load on a temp stale 5.1.0 file triggers migration.
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join("stale.toml");
        fs::write(
            &path,
            "config_schema_version = \"5.1.0\"\n[audio]\nvad_threshold = 0.52\ngpio_button_pin = 26\n[ai]\ntts_length_scale = 1.02\n",
        )
        .expect("write stale");
        let loaded = AppConfig::load(Some(&path)).expect("load stale");
        assert_eq!(loaded.config_schema_version, "5.2.0");
        assert!((loaded.audio.vad_threshold - 0.40).abs() < 1e-6);
        assert!((loaded.ai.tts_length_scale - 1.08).abs() < 1e-6);
        assert_eq!(loaded.audio.gpio_button_pin, 26);
    }
}
