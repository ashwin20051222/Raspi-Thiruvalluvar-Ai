//! Pure-Rust Dioxus Desktop library & launcher for Raspi Thiruvalluvar.
//! Zero cloud URLs, zero Python, strict `unsafe_code = "forbid"`.

#![forbid(unsafe_code)]

mod assets;
mod components;
mod copy;
mod e2e_bridge;
mod state;

use components::adult_screen::AdultScreen;
use components::kids_screen::KidsScreen;
use components::modals::ModalHost;
use components::practice_screen::PracticeScreen;
use components::start_screen::StartScreen;
use components::voice_hud::VoiceHud;
use components::youth_screen::YouthScreen;
#[cfg(feature = "desktop")]
use dioxus::desktop::tao::event::{Event, WindowEvent};
#[cfg(feature = "desktop")]
use dioxus::desktop::tao::window::{Fullscreen, Icon};
#[cfg(feature = "desktop")]
use dioxus::desktop::{
    Config, DesktopContext, LogicalSize, WindowBuilder, use_asset_handler, use_window,
};
#[cfg(all(feature = "mobile", not(feature = "desktop")))]
use dioxus::mobile::{
    Config as MobileConfig, WindowBuilder as MobileWindowBuilder, use_asset_handler,
};
use dioxus::prelude::*;
use kural_backend::BackendHandle;
use kural_core::{
    AgeGroup, AppConfig, AppScreen, BackendCommand, CompactTabHint, Language, ModalKind, Scholar,
    SearchTab, Theme, VoiceTurnSummary,
};
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(feature = "desktop")]
use std::sync::Once;
use std::time::Duration;

#[cfg(feature = "desktop")]
const WINDOW_ICON_PNG: &[u8] = include_bytes!("../../../packaging/linux/icons/128x128.png");

/// Human-facing application identity displayed in window chrome and desktop metadata.
pub const APP_NAME: &str = "Raspi Thiruvalluvar";
/// Primary shipping executable and XDG identifier.
pub const APP_BINARY_NAME: &str = "raspi-thiruvalluvar";

const USAGE_TEXT: &str = "\
Usage: raspi-thiruvalluvar [--config PATH] [--pi-preview | --pi7-preview | --pi7-hd-preview | --kiosk] [--verify-layout] [--e2e-port PORT] [--calibrate-age [OPTIONS]] [--version] [--help]

Options:
  --config PATH     Load configuration from PATH (also via KURAL_CONFIG env var)
  --pi-preview      Force 3.5-inch LCD preview window (480x320)
  --pi7-preview     Force 7-inch standard LCD preview window (800x480)
  --pi7-hd-preview  Force 7-inch HD LCD preview window (1024x600)
  --kiosk           Borderless fullscreen kiosk mode (Raspberry Pi / cage)
  --verify-layout   Run automated headless WebKitGTK DOM geometry audit
  --e2e-port PORT   Bind loopback-only E2E test bridge on 127.0.0.1:PORT
  --calibrate-age   Record live mic utterances (or --wav files) and print f0/F1-F3/VTL/tier
                    probabilities, then exit (no UI). Options: --count N --expect kids|youth|adult
                    --wav PATH --json PATH --max-secs N
  -V, --version     Print version information and exit
  -h, --help        Print this help message and exit";

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct CliOptions {
    config: Option<PathBuf>,
    pi_preview: bool,
    pi7_preview: bool,
    pi7_hd_preview: bool,
    kiosk: bool,
    verify_layout: bool,
    e2e_port: Option<u16>,
    calibrate_age: bool,
    calibrate_args: Vec<String>,
    show_help: bool,
    show_version: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AuditViewport {
    Desktop,
    Pi35,
    Pi7,
    Pi7Hd,
}

impl AuditViewport {
    fn from_mode(mode: &str) -> Self {
        match mode {
            "pi_preview" => Self::Pi35,
            "pi7_preview" => Self::Pi7,
            "pi7_hd_preview" => Self::Pi7Hd,
            _ => Self::Desktop,
        }
    }

    fn is_touch_pi(self) -> bool {
        matches!(self, Self::Pi35 | Self::Pi7 | Self::Pi7Hd)
    }

    fn is_pi35(self) -> bool {
        self == Self::Pi35
    }
}

#[cfg(feature = "desktop")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConnectedScreenTier {
    Pi35Lcd,
    Pi7Lcd,
    Desktop,
}

#[derive(Clone)]
pub(crate) struct BootContext {
    backend: BackendHandle,
    toast_duration_ms: u64,
    audit_viewport: AuditViewport,
    pub(crate) verify_layout: bool,
    e2e_port: Option<u16>,
    #[cfg_attr(not(feature = "desktop"), allow(dead_code))]
    auto_adapt_screen: bool,
}

fn parse_cli_args<I, S>(args: I) -> Result<CliOptions, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut opts = CliOptions::default();
    let mut it = args.into_iter();
    let _bin = it.next();
    while let Some(raw) = it.next() {
        if opts.calibrate_age && !matches!(raw.as_ref(), "--config" | "--help" | "-h") {
            opts.calibrate_args.push(raw.as_ref().to_string());
            continue;
        }
        match raw.as_ref() {
            "--calibrate-age" => opts.calibrate_age = true,
            "--pi-preview" => opts.pi_preview = true,
            "--pi7-preview" => opts.pi7_preview = true,
            "--pi7-hd-preview" => opts.pi7_hd_preview = true,
            "--kiosk" => opts.kiosk = true,
            "--verify-layout" => opts.verify_layout = true,
            "--e2e-port" => {
                let raw_port = it
                    .next()
                    .ok_or_else(|| "missing port after --e2e-port".to_string())?;
                let port: u16 = raw_port
                    .as_ref()
                    .parse()
                    .map_err(|_| format!("invalid port after --e2e-port: {}", raw_port.as_ref()))?;
                opts.e2e_port = Some(port);
            }
            "--config" => {
                let path = it
                    .next()
                    .ok_or_else(|| "missing path after --config".to_string())?;
                opts.config = Some(PathBuf::from(path.as_ref()));
            }
            "--help" | "-h" => {
                opts.show_help = true;
                return Ok(opts);
            }
            "--version" | "-V" => {
                opts.show_version = true;
                return Ok(opts);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(opts)
}

#[cfg(feature = "desktop")]
fn load_window_icon() -> Option<Icon> {
    let img = image::load_from_memory(WINDOW_ICON_PNG).ok()?.into_rgba8();
    let (w, h) = img.dimensions();
    Icon::from_rgba(img.into_raw(), w, h).ok()
}

#[cfg(feature = "desktop")]
fn logical_monitor_size(phys_w: u32, phys_h: u32, scale_factor: f64) -> (f64, f64) {
    let scale = if scale_factor.is_finite() && scale_factor > 0.0 {
        scale_factor
    } else {
        1.0
    };
    (f64::from(phys_w) / scale, f64::from(phys_h) / scale)
}

#[cfg(feature = "desktop")]
fn classify_connected_screen(logical_w: f64, logical_h: f64) -> ConnectedScreenTier {
    if logical_w <= 560.0 && logical_h <= 380.0 {
        ConnectedScreenTier::Pi35Lcd
    } else if logical_w <= 1060.0 && logical_h <= 640.0 {
        ConnectedScreenTier::Pi7Lcd
    } else {
        ConnectedScreenTier::Desktop
    }
}

#[cfg(feature = "desktop")]
fn should_auto_adapt_screen(viewport_mode: &str, cli: &CliOptions) -> bool {
    let has_cli_override = cli.kiosk || cli.pi_preview || cli.pi7_preview || cli.pi7_hd_preview;
    !has_cli_override && !cli.verify_layout && cli.e2e_port.is_none() && viewport_mode == "desktop"
}

#[cfg(feature = "desktop")]
fn apply_connected_screen_adaptation(window: &DesktopContext) -> bool {
    let Some(monitor) = window
        .current_monitor()
        .or_else(|| window.primary_monitor())
    else {
        return false;
    };
    let phys = monitor.size();
    let (logical_w, logical_h) =
        logical_monitor_size(phys.width, phys.height, monitor.scale_factor());
    match classify_connected_screen(logical_w, logical_h) {
        ConnectedScreenTier::Pi35Lcd => {
            window.set_decorations(false);
            window.set_inner_size(LogicalSize::new(logical_w, logical_h));
            window.set_maximized(true);
        }
        ConnectedScreenTier::Pi7Lcd => {
            window.set_inner_size(LogicalSize::new(logical_w, logical_h));
            window.set_maximized(true);
        }
        ConnectedScreenTier::Desktop => {}
    }
    true
}

fn effective_viewport_mode(config_mode: &str, cli: &CliOptions) -> &'static str {
    if cli.kiosk {
        "kiosk"
    } else if cli.pi_preview {
        "pi_preview"
    } else if cli.pi7_preview {
        "pi7_preview"
    } else if cli.pi7_hd_preview {
        "pi7_hd_preview"
    } else if config_mode == "kiosk" {
        "kiosk"
    } else if config_mode == "pi_preview" {
        "pi_preview"
    } else if config_mode == "pi7_preview" {
        "pi7_preview"
    } else if config_mode == "pi7_hd_preview" {
        "pi7_hd_preview"
    } else {
        "desktop"
    }
}

#[cfg(feature = "desktop")]
fn build_desktop_config(mode: &str, backend: BackendHandle) -> Config {
    let mut wb = WindowBuilder::new().with_title(APP_NAME);
    if let Some(icon) = load_window_icon() {
        wb = wb.with_window_icon(Some(icon));
    }
    wb = match mode {
        "kiosk" => wb
            .with_decorations(false)
            .with_fullscreen(Some(Fullscreen::Borderless(None))),
        "pi_preview" => wb
            .with_inner_size(LogicalSize::new(480.0, 320.0))
            .with_resizable(false),
        "pi7_preview" => wb
            .with_inner_size(LogicalSize::new(800.0, 480.0))
            .with_resizable(false),
        "pi7_hd_preview" => wb
            .with_inner_size(LogicalSize::new(1024.0, 600.0))
            .with_resizable(false),
        _ => wb
            .with_inner_size(LogicalSize::new(1280.0, 720.0))
            .with_min_inner_size(LogicalSize::new(480.0, 320.0))
            .with_resizable(true),
    };

    let head = format!(
        r#"
        <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no, viewport-fit=cover">
        <style>html,body{{width:100%;height:100dvh;margin:0;overflow:hidden;background:#0B1412;}}</style>
        <script>document.title = "{APP_NAME}";</script>
    "#
    );

    let shutdown_once = Arc::new(Once::new());
    let shutdown_handle = backend;

    Config::new()
        .with_window(wb)
        .with_menu(None)
        .with_data_directory(std::env::temp_dir().join("kural-webkit-cache"))
        .with_disable_context_menu(true)
        .with_disable_drag_drop_handler(true)
        .with_navigation_handler(|uri| uri.starts_with("dioxus://"))
        .with_background_color((11, 20, 18, 255))
        .with_custom_head(head)
        .with_custom_event_handler(move |event, _| match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            }
            | Event::LoopDestroyed => {
                let handle = shutdown_handle.clone();
                shutdown_once.call_once(move || handle.shutdown_ref());
            }
            _ => {}
        })
}

#[cfg(any(all(feature = "mobile", not(feature = "desktop")), test))]
fn build_mobile_index_html() -> String {
    format!(
        r#"<!DOCTYPE html>
<html>
    <head>
        <meta charset="utf-8">
        <title>{APP_NAME}</title>
        <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no, viewport-fit=cover">
        <style>html,body{{width:100%;height:100dvh;margin:0;overflow-x:hidden;background:#0B1412;color:#E9DFCA;}}</style>
    </head>
    <body>
        <div id="main"></div>
        <!-- MODULE LOADER -->
    </body>
</html>"#
    )
}

#[cfg(all(feature = "mobile", not(feature = "desktop")))]
fn build_mobile_config() -> MobileConfig {
    let wb = MobileWindowBuilder::new().with_title(APP_NAME);
    MobileConfig::new()
        .with_window(wb)
        .with_custom_index(build_mobile_index_html())
        .with_disable_context_menu(true)
        .with_disable_drag_drop_handler(true)
        .with_navigation_handler(|uri| {
            let lower = uri.to_ascii_lowercase();
            lower.starts_with("dioxus://")
                || lower.starts_with("kural://")
                || lower.split_once("://").is_some_and(|(scheme, rest)| {
                    (scheme == "http" || scheme == "https") && rest.starts_with("dioxus.")
                })
        })
        .with_background_color((11, 20, 18, 255))
}

#[cfg(all(target_os = "android", feature = "mobile", not(feature = "desktop")))]
#[derive(Clone)]
struct MobileBootError(String);

#[cfg(all(target_os = "android", feature = "mobile", not(feature = "desktop")))]
fn mobile_error_app() -> Element {
    let err = use_context::<MobileBootError>();
    rsx! { DiagnosticErrorCard { message: err.0 } }
}

#[cfg(all(target_os = "android", feature = "mobile", not(feature = "desktop")))]
#[component]
fn DiagnosticErrorCard(message: String) -> Element {
    rsx! {
        div {
            id: "startup-error-screen",
            style: "min-height:100dvh; box-sizing:border-box; padding:calc(24px + env(safe-area-inset-top)) 18px calc(24px + env(safe-area-inset-bottom)); display:flex; align-items:center; justify-content:center; background:#0B1412; color:#E9DFCA; font-family:sans-serif;",
            div {
                style: "width:100%; max-width:460px; border:1px solid #C89B3C; border-radius:16px; background:#12201D; padding:22px 20px; box-sizing:border-box; box-shadow:0 12px 32px rgba(0,0,0,0.45);",
                h1 {
                    style: "margin:0 0 6px; font-size:20px; font-weight:800; color:#F2C96B;",
                    "{APP_NAME}"
                }
                p {
                    style: "margin:0 0 14px; font-size:14px; color:#B7C4BF; line-height:1.45;",
                    "Offline storage could not be initialized on this device. Please ensure free storage is available and reopen the app."
                }
                p {
                    style: "margin:0 0 12px; font-size:14px; color:#B7C4BF; line-height:1.5;",
                    "இந்த சாதனத்தில் ஆஃப்லைன் சேமிப்பகத்தைத் தொடங்க முடியவில்லை. போதுமான சேமிப்பிடம் உள்ளதா என்பதைச் சரிபார்த்து செயலியை மீண்டும் திறக்கவும்."
                }
                pre {
                    style: "margin:0; padding:12px; border-radius:10px; background:#09110F; border:1px solid rgba(200,155,60,0.35); color:#F49B8E; font-family:monospace; font-size:12px; line-height:1.45; white-space:pre-wrap; word-break:break-word;",
                    "{message}"
                }
            }
        }
    }
}

#[cfg(any(target_os = "android", test))]
const ANDROID_ASSET_VERSION: &str = env!("CARGO_PKG_VERSION");
#[cfg(any(target_os = "android", test))]
const ANDROID_ASSET_SENTINEL_NAME: &str = ".kural_assets_version";

#[cfg(any(target_os = "android", test))]
fn asset_sentinel_matches(base_dir: &std::path::Path, expected_version: &str) -> bool {
    let sentinel_path = base_dir.join(ANDROID_ASSET_SENTINEL_NAME);
    std::fs::read_to_string(sentinel_path)
        .map(|s| s.trim() == expected_version)
        .unwrap_or(false)
}

#[cfg(any(target_os = "android", test))]
fn write_asset_sentinel(base_dir: &std::path::Path, version: &str) -> Result<(), String> {
    let sentinel_path = base_dir.join(ANDROID_ASSET_SENTINEL_NAME);
    let tmp = base_dir.join(format!("{ANDROID_ASSET_SENTINEL_NAME}.tmp"));
    std::fs::write(&tmp, version).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &sentinel_path)
        .map_err(|e| format!("rename {}: {e}", sentinel_path.display()))?;
    Ok(())
}

#[cfg(any(target_os = "android", test))]
fn write_if_changed(
    path: &std::path::Path,
    bytes: &[u8],
    version_matches: bool,
) -> Result<bool, String> {
    let up_to_date = version_matches
        && std::fs::metadata(path)
            .map(|m| m.is_file() && m.len() == bytes.len() as u64)
            .unwrap_or(false);
    if up_to_date {
        return Ok(false);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
    }
    let tmp_name = path
        .file_name()
        .map(|n| format!("{}.tmp", n.to_string_lossy()))
        .unwrap_or_else(|| "asset.tmp".to_string());
    let tmp = path.with_file_name(tmp_name);
    std::fs::write(&tmp, bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
    Ok(true)
}

#[cfg(any(target_os = "android", test))]
fn android_storage_candidates(
    kural_data_dir: Option<PathBuf>,
    home: Option<PathBuf>,
    xdg_data_home: Option<PathBuf>,
    tmpdir: Option<PathBuf>,
    scanned_user_dirs: Vec<PathBuf>,
) -> Vec<PathBuf> {
    let mut candidates = Vec::with_capacity(8);
    if let Some(dir) = kural_data_dir.filter(|p| !p.as_os_str().is_empty()) {
        candidates.push(dir);
    }
    candidates.push(PathBuf::from("/data/user/0/com.raspi.thiruvalluvar/files"));
    candidates.push(PathBuf::from("/data/data/com.raspi.thiruvalluvar/files"));
    for dir in scanned_user_dirs {
        candidates.push(dir);
    }
    if let Some(h) = home.filter(|p| !p.as_os_str().is_empty() && p != std::path::Path::new("/")) {
        candidates.push(h);
    }
    if let Some(xdg) = xdg_data_home.filter(|p| !p.as_os_str().is_empty()) {
        candidates.push(xdg.join("raspi-thiruvalluvar"));
    }
    if let Some(tmp) = tmpdir.filter(|p| !p.as_os_str().is_empty()) {
        candidates.push(tmp.join("raspi-thiruvalluvar"));
    }
    candidates.push(std::env::temp_dir().join("raspi-thiruvalluvar"));
    candidates
}

#[cfg(any(target_os = "android", test))]
fn dir_is_writable(dir: &std::path::Path) -> bool {
    if std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    let probe = dir.join(".kural_write_probe");
    if std::fs::write(&probe, b"ok").is_err() {
        return false;
    }
    let _ = std::fs::remove_file(&probe);
    true
}

#[cfg(any(target_os = "android", test))]
fn render_android_config_toml(
    db_path: &std::path::Path,
    user_db_path: &std::path::Path,
    models_dir: &std::path::Path,
) -> String {
    let esc = |p: &std::path::Path| p.to_string_lossy().replace('\\', "/").replace('"', "\\\"");
    format!(
        r#"config_schema_version = "{schema_version}"

[paths]
kural_db = "{kural_db}"
user_state_db = "{user_db}"
models_dir = "{models}"

[audio]
gpio_button_enabled = false
gpio_button_pin = 26

[ai]
llm_auto_spawn = false
reranker_enabled = false

[ui]
viewport_mode = "desktop"
toast_duration_ms = 4500

[telemetry]
trace_enabled = false

[governance]
verify_manifest_on_startup = false
strict_manifest = false
sentence_governance_enabled = true
"#,
        schema_version = kural_core::CONFIG_SCHEMA_VERSION,
        kural_db = esc(db_path),
        user_db = esc(user_db_path),
        models = esc(models_dir),
    )
}

#[cfg(target_os = "android")]
fn load_android_config() -> Result<AppConfig, String> {
    const KURAL_DB_BYTES: &[u8] = include_bytes!("../../../data/thirukkural.db");
    const PRACTICE_FILES: &[(&str, &[u8])] = &[
        (
            "audio/sfx/clap.wav",
            include_bytes!("../../../assets/practice/audio/sfx/clap.wav"),
        ),
        (
            "audio/feedback/en/adult_wrong.wav",
            include_bytes!("../../../assets/practice/audio/feedback/en/adult_wrong.wav"),
        ),
        (
            "audio/feedback/en/kids_correct.wav",
            include_bytes!("../../../assets/practice/audio/feedback/en/kids_correct.wav"),
        ),
        (
            "audio/feedback/en/kids_oops.wav",
            include_bytes!("../../../assets/practice/audio/feedback/en/kids_oops.wav"),
        ),
        (
            "audio/feedback/en/youth_wrong.wav",
            include_bytes!("../../../assets/practice/audio/feedback/en/youth_wrong.wav"),
        ),
        (
            "audio/feedback/ta/adult_wrong.wav",
            include_bytes!("../../../assets/practice/audio/feedback/ta/adult_wrong.wav"),
        ),
        (
            "audio/feedback/ta/kids_correct.wav",
            include_bytes!("../../../assets/practice/audio/feedback/ta/kids_correct.wav"),
        ),
        (
            "audio/feedback/ta/kids_oops.wav",
            include_bytes!("../../../assets/practice/audio/feedback/ta/kids_oops.wav"),
        ),
        (
            "audio/feedback/ta/youth_wrong.wav",
            include_bytes!("../../../assets/practice/audio/feedback/ta/youth_wrong.wav"),
        ),
        (
            "images/practice_bg_dark.webp",
            include_bytes!("../../../assets/practice/images/practice_bg_dark.webp"),
        ),
        (
            "images/practice_bg_light.webp",
            include_bytes!("../../../assets/practice/images/practice_bg_light.webp"),
        ),
        (
            "images/practice_hero_dark.webp",
            include_bytes!("../../../assets/practice/images/practice_hero_dark.webp"),
        ),
        (
            "images/practice_hero_light.webp",
            include_bytes!("../../../assets/practice/images/practice_hero_light.webp"),
        ),
        (
            "video/valluvar_dark.webm",
            include_bytes!("../../../assets/practice/video/valluvar_dark.webm"),
        ),
        (
            "video/valluvar_light.webm",
            include_bytes!("../../../assets/practice/video/valluvar_light.webm"),
        ),
    ];

    let mut scanned_user_dirs = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/data/user") {
        for entry in entries.flatten() {
            let candidate = entry.path().join("com.raspi.thiruvalluvar/files");
            if candidate.is_dir() {
                scanned_user_dirs.push(candidate);
            }
        }
    }

    let candidates = android_storage_candidates(
        std::env::var_os("KURAL_DATA_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from),
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from),
        std::env::var_os("XDG_DATA_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from),
        std::env::var_os("TMPDIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from),
        scanned_user_dirs,
    );
    let base = candidates
        .into_iter()
        .find(|dir| dir_is_writable(dir))
        .ok_or_else(|| "no writable Android app storage directory found".to_string())?;

    let version_matches = asset_sentinel_matches(&base, ANDROID_ASSET_VERSION);

    let db_path = base.join("data").join("thirukkural.db");
    write_if_changed(&db_path, KURAL_DB_BYTES, version_matches)?;

    let practice_dir = base.join("assets").join("practice");
    for (rel, bytes) in PRACTICE_FILES {
        write_if_changed(&practice_dir.join(rel), bytes, version_matches)?;
    }
    if !version_matches {
        write_asset_sentinel(&base, ANDROID_ASSET_VERSION)?;
    }

    let user_db_path = base.join("data").join("user_state.db");
    let models_dir = base.join("models");
    let _ = std::fs::create_dir_all(&models_dir);

    let cfg_path = base.join("config.toml");
    let cfg_toml = render_android_config_toml(&db_path, &user_db_path, &models_dir);
    let tmp_cfg = base.join("config.toml.tmp");
    std::fs::write(&tmp_cfg, cfg_toml).map_err(|e| format!("write {}: {e}", tmp_cfg.display()))?;
    std::fs::rename(&tmp_cfg, &cfg_path)
        .map_err(|e| format!("rename {}: {e}", cfg_path.display()))?;
    AppConfig::load(Some(&cfg_path)).map_err(|e| e.to_string())
}

/// Launch the desktop GUI application (shared by `raspi-thiruvalluvar` and `kural-app`).
pub fn run_app() {
    kural_backend::init_tracing();
    let cli = match parse_cli_args(std::env::args()) {
        Ok(opts) => opts,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };

    if cli.show_help {
        println!("{USAGE_TEXT}");
        return;
    }
    if cli.show_version {
        println!("{APP_BINARY_NAME} {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    if cli.calibrate_age {
        let opts = match kural_backend::parse_calibration_args(&cli.calibrate_args) {
            Ok(o) => o,
            Err(msg) => {
                eprintln!("{msg}\n{}", kural_backend::CALIBRATION_USAGE);
                std::process::exit(2);
            }
        };
        let config = match AppConfig::load(cli.config.as_deref()) {
            Ok(c) => c,
            Err(err) => {
                eprintln!("Failed to load configuration: {err}");
                std::process::exit(1);
            }
        };
        std::process::exit(kural_backend::execute_calibration_cli(&config, &opts));
    }

    #[cfg(target_os = "android")]
    {
        dioxus::logger::tracing::info!("Initializing {APP_NAME} on Android");
        let init_result = load_android_config().and_then(|config| {
            let viewport_mode = effective_viewport_mode(&config.ui.viewport_mode, &cli);
            let toast_duration_ms = config.ui.toast_duration_ms;
            let backend = BackendHandle::start(config)
                .map_err(|err| format!("Failed to start offline {APP_NAME} backend: {err}"))?;
            Ok((backend, viewport_mode, toast_duration_ms))
        });

        #[cfg(all(feature = "mobile", not(feature = "desktop")))]
        {
            let mobile_cfg = build_mobile_config();
            match init_result {
                Ok((backend, viewport_mode, toast_duration_ms)) => {
                    let boot = BootContext {
                        backend,
                        toast_duration_ms,
                        audit_viewport: AuditViewport::from_mode(viewport_mode),
                        verify_layout: cli.verify_layout,
                        e2e_port: cli.e2e_port,
                        auto_adapt_screen: false,
                    };
                    dioxus::LaunchBuilder::mobile()
                        .with_cfg(mobile_cfg)
                        .with_context(boot)
                        .launch(app);
                }
                Err(err) => {
                    dioxus::logger::tracing::error!("Android offline initialization failed: {err}");
                    eprintln!("Android offline initialization failed: {err}");
                    dioxus::LaunchBuilder::mobile()
                        .with_cfg(mobile_cfg)
                        .with_context(MobileBootError(err))
                        .launch(mobile_error_app);
                }
            }
            return;
        }
        #[cfg(not(all(feature = "mobile", not(feature = "desktop"))))]
        {
            let _ = init_result;
        }
    }

    #[cfg(not(target_os = "android"))]
    {
        let config = match AppConfig::load(cli.config.as_deref()) {
            Ok(c) => c,
            Err(err) => {
                eprintln!("Failed to load configuration: {err}");
                std::process::exit(1);
            }
        };

        let viewport_mode = effective_viewport_mode(&config.ui.viewport_mode, &cli);
        let toast_duration_ms = config.ui.toast_duration_ms;

        let backend = match BackendHandle::start(config) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Failed to start offline {APP_NAME} backend: {err}");
                std::process::exit(1);
            }
        };

        #[cfg(feature = "desktop")]
        {
            let auto_adapt_screen = should_auto_adapt_screen(viewport_mode, &cli);
            let desktop_cfg = build_desktop_config(viewport_mode, backend.clone());
            let boot = BootContext {
                backend,
                toast_duration_ms,
                audit_viewport: AuditViewport::from_mode(viewport_mode),
                verify_layout: cli.verify_layout,
                e2e_port: cli.e2e_port,
                auto_adapt_screen,
            };

            dioxus::LaunchBuilder::desktop()
                .with_context(boot)
                .with_cfg(desktop_cfg)
                .launch(app);
        }

        #[cfg(all(feature = "mobile", not(feature = "desktop")))]
        {
            let mobile_cfg = build_mobile_config();
            let boot = BootContext {
                backend,
                toast_duration_ms,
                audit_viewport: AuditViewport::from_mode(viewport_mode),
                verify_layout: cli.verify_layout,
                e2e_port: cli.e2e_port,
                auto_adapt_screen: false,
            };

            dioxus::LaunchBuilder::mobile()
                .with_cfg(mobile_cfg)
                .with_context(boot)
                .launch(app);
        }

        #[cfg(not(any(feature = "desktop", feature = "mobile")))]
        {
            let _ = (backend, toast_duration_ms, viewport_mode, cli);
            compile_error!("Enable either the 'desktop' or 'mobile' feature on kural-app");
        }
    }
}

fn app() -> Element {
    #[cfg(any(feature = "desktop", feature = "mobile"))]
    use_asset_handler("kural", assets::serve_kural_asset);

    #[cfg(feature = "desktop")]
    let desktop_window = use_window();
    let boot = use_context::<BootContext>();
    let mut ctx = state::provide_app_context(boot.backend.clone(), boot.toast_duration_ms);
    let snap = ctx.snapshot.read().clone();

    #[cfg(feature = "desktop")]
    if boot.auto_adapt_screen {
        use_hook(move || {
            let window = desktop_window.clone();
            if !apply_connected_screen_adaptation(&window) {
                spawn(async move {
                    tokio::time::sleep(Duration::from_millis(120)).await;
                    let _ = apply_connected_screen_adaptation(&window);
                });
            }
        });
    }

    if let Some(port) = boot.e2e_port {
        let e2e_ctx = ctx;
        use_hook(move || {
            e2e_bridge::spawn_e2e_server(port, e2e_ctx);
        });
    }

    if boot.verify_layout {
        let backend_exit = boot.backend.clone();
        let viewport = boot.audit_viewport;
        use_hook(move || {
            spawn(async move {
                let ok = run_layout_audit(&mut ctx, viewport).await;
                let _ = std::thread::spawn(move || backend_exit.shutdown_ref()).join();
                std::process::exit(if ok { 0 } else { 1 });
            });
        });
    }

    use_effect(move || {
        let current = ctx.snapshot.read();
        let lang_code = match current.prefs.lang {
            Language::Tamil => "ta",
            Language::English => "en",
        };
        let theme_code = match current.prefs.theme {
            Theme::Dark => "dark",
            Theme::Light => "light",
        };
        let js = format!(
            "document.title = '{APP_NAME}'; document.documentElement.lang = '{lang_code}'; document.documentElement.setAttribute('data-theme', '{theme_code}');"
        );
        let _ = dioxus::document::eval(&js);
    });

    rsx! {
        document::Link { rel: "stylesheet", href: "/kural/fonts.css" }
        document::Link { rel: "stylesheet", href: "/kural/app.css" }
        match snap.screen {
            AppScreen::Start => rsx! { StartScreen {} },
            AppScreen::Kids => rsx! { KidsScreen {} },
            AppScreen::Youth => rsx! { YouthScreen {} },
            AppScreen::Adult => rsx! { AdultScreen {} },
            AppScreen::Practice => rsx! { PracticeScreen {} },
        }
        ModalHost {}
        VoiceHud {}
    }
}

async fn check_dom_state(label: &str, viewport: AuditViewport, expect_kural: bool) -> bool {
    let is_touch = viewport.is_touch_pi();
    let is_pi35 = viewport.is_pi35();
    let is_pi7 = matches!(viewport, AuditViewport::Pi7 | AuditViewport::Pi7Hd);
    let expect_ai_empty = label == "Modal/AiChat/Empty";
    let expect_ai_populated = label == "Modal/AiChat/VoiceTurn";
    tokio::time::sleep(Duration::from_millis(140)).await;
    let js = format!(
        r#"return (() => {{
            const root = document.documentElement;
            const sh = root.scrollHeight, ch = root.clientHeight;
            const sw = root.scrollWidth, cw = root.clientWidth;
            const iw = window.innerWidth, ih = window.innerHeight;
            const errs = [];
            if (sh > ch) errs.push(`scrollH(${{sh}})>${{ch}}`);
            if (sw > cw) errs.push(`scrollW(${{sw}})>${{cw}}`);
            if (sh > ih + 1) errs.push(`scrollH(${{sh}})>innerH(${{ih}})`);
            if (sw > iw + 1) errs.push(`scrollW(${{sw}})>innerW(${{iw}})`);

            const shell = document.getElementById('app-shell') || document.querySelector('.pi-root');
            if (shell) {{
                const sr = shell.getBoundingClientRect();
                if (shell.scrollHeight > shell.clientHeight + 1) errs.push(`shellScrollH(${{shell.scrollHeight}})>${{shell.clientHeight}}`);
                if (sr.height > ch + 1) errs.push(`shellH(${{sr.height}})>${{ch}}`);
            }}

            const hdr = document.getElementById('main-header');
            if (hdr) {{
                const hr = hdr.getBoundingClientRect();
                if ({is_pi7} && hr.height > 56) errs.push(`hdrWrapH(${{hr.height.toFixed(1)}})>56`);
                const clusters = Array.from(hdr.querySelectorAll(':scope > .header-cluster')).filter(el => {{
                    const r = el.getBoundingClientRect();
                    return r.width > 0 && r.height > 0;
                }});
                if (clusters.length === 2) {{
                    const c0 = clusters[0].getBoundingClientRect();
                    const c1 = clusters[1].getBoundingClientRect();
                    if (c0.right > c1.left + 2) errs.push(`hdrCollide(${{c0.right.toFixed(1)}}>${{c1.left.toFixed(1)}})`);
                    if (Math.abs(c0.top - c1.top) > 16) errs.push(`hdrClusterWrap(${{c0.top.toFixed(1)}}vs${{c1.top.toFixed(1)}})`);
                }}
            }}

            const modal = document.querySelector('.modal-card');
            if (!{is_pi35}) {{
                for (const el of document.querySelectorAll('.pi-only')) {{
                    if (el.classList.contains('offline-dot')) continue;
                    const r = el.getBoundingClientRect();
                    if (r.width > 0 || r.height > 0) {{
                        errs.push(`piOnlyLeaked(${{el.id || el.className}}:${{r.width.toFixed(0)}}x${{r.height.toFixed(0)}})`);
                    }}
                }}
            }}
            if (modal) {{
                const mr = modal.getBoundingClientRect();
                if (modal.scrollHeight > modal.clientHeight + 1) errs.push(`modalScrollH(${{modal.scrollHeight}})>${{modal.clientHeight}}`);
                const mBody = modal.querySelector('.modal-body');
                if (mBody) {{
                    if (mBody.scrollWidth > mBody.clientWidth + 1) {{
                        errs.push(`modalBodyScrollW(${{mBody.scrollWidth}})>${{mBody.clientWidth}}`);
                    }}
                    if ({is_pi35} && mBody.scrollHeight > mBody.clientHeight + 1) {{
                        errs.push(`modalBodyScrollH(${{mBody.scrollHeight}})>${{mBody.clientHeight}}`);
                    }}
                }}
                if ({is_pi35} && mr.height > 305) errs.push(`modalH(${{mr.height}})>305`);
                if ({is_pi7} && mr.height > ch - 30) errs.push(`modalH(${{mr.height}})>${{ch - 30}}`);
                if ({is_pi7} && mr.right > cw + 1) errs.push(`modalRight(${{mr.right}})>${{cw}}`);
            }} else if ({is_pi7}) {{
                // Verify primary stage columns are horizontally adjacent (NEVER stacked vertically)
                const zone2 = document.querySelector('.pi-zone-2');
                if (zone2) {{
                    const lEl = zone2.querySelector('.pi-hero-col');
                    const rEl = zone2.querySelector('.pi-right-col');
                    if (!lEl || !rEl) {{
                        errs.push('missingStartCols');
                    }} else {{
                        const lr = lEl.getBoundingClientRect();
                        const rr = rEl.getBoundingClientRect();
                        if (lr.width <= 0 || rr.width <= 0) errs.push(`zeroStartCol(${{lr.width}}x${{rr.width}})`);
                        if (lr.right > rr.left + 4) errs.push(`startStackedX(L.r=${{lr.right.toFixed(1)}}>R.l=${{rr.left.toFixed(1)}})`);
                        if (Math.abs(lr.top - rr.top) > 24) {{
                            errs.push(`startStackedY(L.t=${{lr.top.toFixed(1)}},R.t=${{rr.top.toFixed(1)}})`);
                        }}
                    }}
                    const ageCards = Array.from(zone2.querySelectorAll('.pi-age-card')).map(el => el.getBoundingClientRect());
                    if (ageCards.length === 3) {{
                        for (let i = 1; i < ageCards.length; i++) {{
                            if (Math.abs(ageCards[i].top - ageCards[0].top) > 8 || ageCards[i - 1].right > ageCards[i].left + 4) {{
                                errs.push(`ageGridStacked(${{i}})`);
                            }}
                        }}
                    }}
                }}

                const stage = document.getElementById('main-stage');
                if (stage) {{
                    const stRect = stage.getBoundingClientRect();
                    const cols = Array.from(stage.querySelectorAll(':scope > section')).filter(el => {{
                        const r = el.getBoundingClientRect();
                        return r.width > 0 && r.height > 0;
                    }});
                    if (cols.length !== 2) {{
                        errs.push(`stageCols(${{cols.length}})!=2`);
                    }} else {{
                        const lr = cols[0].getBoundingClientRect();
                        const rr = cols[1].getBoundingClientRect();
                        if (lr.right > rr.left + 4) errs.push(`colsStackedX(L.r=${{lr.right.toFixed(1)}}>R.l=${{rr.left.toFixed(1)}})`);
                        if (Math.abs(lr.top - rr.top) > 24) errs.push(`colsStackedY(L.t=${{lr.top.toFixed(1)}},R.t=${{rr.top.toFixed(1)}})`);
                        if (rr.bottom > stRect.bottom + 2) errs.push(`rightColOverflow(${{rr.bottom.toFixed(1)}}>${{stRect.bottom.toFixed(1)}})`);
                        if (lr.bottom > stRect.bottom + 2) errs.push(`leftColOverflow(${{lr.bottom.toFixed(1)}}>${{stRect.bottom.toFixed(1)}})`);
                        const rKids = Array.from(cols[1].children).map(el => el.getBoundingClientRect()).filter(r => r.width > 0 && r.height > 0);
                        for (let i = 1; i < rKids.length; i++) {{
                            if (rKids[i - 1].bottom > rKids[i].top + 2) {{
                                errs.push(`rightCardsOverlap(${{i}}:${{rKids[i - 1].bottom.toFixed(1)}}>${{rKids[i].top.toFixed(1)}})`);
                            }}
                        }}
                    }}
                }}

                for (const card of document.querySelectorAll('#kural-card, .royal-card-secondary, .clay-card, .pi-voice-card, .kural-center-verse, .comm-box')) {{
                    if (card.classList.contains('pi-only')) continue;
                    const r = card.getBoundingClientRect();
                    if (r.width > 0 && r.height > 0 && card.scrollHeight > card.clientHeight + 3) {{
                        errs.push(`cardClipped(${{card.id || card.className}}:sh=${{card.scrollHeight}}>ch=${{card.clientHeight}})`);
                    }}
                }}

                const kCard = document.getElementById('kural-card');
                if (kCard) {{
                    const kh = document.getElementById('kural-card-header');
                    const kc = document.getElementById('kural-couplet');
                    const ka = document.getElementById('kural-actions');
                    if (kh && kc) {{
                        const khr = kh.getBoundingClientRect();
                        const kcr = kc.getBoundingClientRect();
                        if (kcr.top < khr.bottom - 2) errs.push(`coupletOverlapsHdr(${{kcr.top.toFixed(1)}}<${{khr.bottom.toFixed(1)}})`);
                    }}
                    if (ka) {{
                        const kar = ka.getBoundingClientRect();
                        if (kar.height > 48) errs.push(`actionsWrapped(h=${{kar.height.toFixed(1)}})`);
                    }}
                }}

                const commBody = document.getElementById('comm-body');
                if (commBody) {{
                    const cbr = commBody.getBoundingClientRect();
                    if (cbr.height < 34) errs.push(`commBodyCrushed(h=${{cbr.height.toFixed(1)}})`);
                }}

                const dock = document.querySelector('.desktop-footer-dock');
                if (dock) {{
                    const dr = dock.getBoundingClientRect();
                    if (dr.height <= 0 || dr.height > 64) errs.push(`dockH(${{dr.height.toFixed(1)}})`);
                    const dKids = Array.from(dock.children).map(el => el.getBoundingClientRect()).filter(r => r.width > 0 && r.height > 0);
                    for (let i = 1; i < dKids.length; i++) {{
                        if (dKids[i - 1].right > dKids[i].left + 2) errs.push(`dockOverlap(${{i}})`);
                        if (Math.abs(dKids[i].top - dKids[0].top) > 20) errs.push(`dockWrap(${{i}})`);
                    }}
                    const cGrp = dock.querySelector('.dock-center-group');
                    if (cGrp) {{
                        const gKids = Array.from(cGrp.children).map(el => el.getBoundingClientRect()).filter(r => r.width > 0 && r.height > 0);
                        for (let i = 1; i < gKids.length; i++) {{
                            if (gKids[i - 1].right > gKids[i].left + 2) errs.push(`dockCenterOverlap(${{i}})`);
                        }}
                    }}
                }}
                const piDock = document.getElementById('pi-zone-3');
                if (piDock && {is_pi35}) {{
                    const pTiles = Array.from(piDock.children).map(el => ({{ el, r: el.getBoundingClientRect() }})).filter(x => x.r.width > 0 && x.r.height > 0);
                    for (let i = 1; i < pTiles.length; i++) {{
                        if (pTiles[i - 1].r.right > pTiles[i].r.left + 2) errs.push(`piDockOverlap(${{i}})`);
                        if (pTiles[i].r.width < 43.5 || pTiles[i].r.height < 43.5) errs.push(`piDockTapSmall(${{pTiles[i].el.id || i}}:${{pTiles[i].r.width.toFixed(0)}}x${{pTiles[i].r.height.toFixed(0)}})`);
                    }}
                    const piPr = document.getElementById('pi-practice-btn');
                    if (piPr) {{
                        const pr = piPr.getBoundingClientRect();
                        if (pr.width < 44 || pr.height < 44) errs.push(`piPracticeTapSmall(${{pr.width.toFixed(0)}}x${{pr.height.toFixed(0)}})`);
                    }}
                }}
            }}

            if (document.querySelector('.adult-main-col, .adult-side-col') && document.querySelector('.adult-themes-card')) {{
                errs.push('themesCardPresent');
            }}

            if ({expect_kural}) {{
                const c = document.getElementById('kural-couplet');
                if (c) {{
                    const fs = parseFloat(getComputedStyle(c).fontSize);
                    const minFs = (!{is_touch} && document.documentElement.lang === 'en') ? 16 : 14;
                    if (fs < minFs) errs.push(`coupletFont(${{fs}})<${{minFs}}`);
                    const txt = (c.textContent || '').trim();
                    if (!txt) errs.push('coupletEmpty');
                    if (document.documentElement.lang === 'en') {{
                        if (!/[A-Za-z]/.test(txt)) errs.push('coupletNotEnglish');
                        if (/[\u0B80-\u0BFF]/.test(txt)) errs.push('coupletHasTamilInEn');
                    }} else if (!/[\u0B80-\u0BFF]/.test(txt)) {{
                        errs.push('coupletNotTamil');
                    }}
                }}
                for (const el of document.querySelectorAll('#kural-meaning, #comm-body, .pi-prose-text')) {{
                    const r = el.getBoundingClientRect();
                    if (r.width > 0 && r.height > 0) {{
                        const fs = parseFloat(getComputedStyle(el).fontSize);
                        if (fs < 14) errs.push(`proseFont(${{fs}})<14`);
                    }}
                }}
            }}
            {{
                const docLang = document.documentElement.lang;
                const toggleEl = document.getElementById('lang-toggle');
                const appRoot = document.getElementById('main') || document.body;
                const isIgnored = (node) => {{
                    const el = node.nodeType === Node.TEXT_NODE ? node.parentElement : node;
                    if (!el) return true;
                    if (toggleEl && (el === toggleEl || toggleEl.contains(el))) return true;
                    if (el.closest('[data-script-exempt="true"]')) return true;
                    const tag = el.tagName;
                    if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'NOSCRIPT') return true;
                    const cs = getComputedStyle(el);
                    if (cs.display === 'none' || cs.visibility === 'hidden') return true;
                    const r = el.getBoundingClientRect();
                    return r.width <= 0 && r.height <= 0;
                }};
                const checkLeak = (val, src) => {{
                    if (!val) return;
                    if (docLang === 'en' && /[\u0B80-\u0BFF]/.test(val)) {{
                        errs.push(`enDomTamilLeak(${{src}}:${{val.slice(0, 32)}})`);
                    }} else if (docLang === 'ta' && /[A-Za-z]/.test(val)) {{
                        errs.push(`taDomAsciiLeak(${{src}}:${{val.slice(0, 32)}})`);
                    }}
                }};
                const walker = document.createTreeWalker(appRoot, NodeFilter.SHOW_TEXT);
                let tn;
                while ((tn = walker.nextNode())) {{
                    const t = (tn.textContent || '').trim();
                    if (t && !isIgnored(tn)) checkLeak(t, 'text');
                }}
                for (const el of appRoot.querySelectorAll('[aria-label],[title],[alt],[placeholder]')) {{
                    if (isIgnored(el)) continue;
                    for (const attr of ['aria-label', 'title', 'alt', 'placeholder']) {{
                        checkLeak(el.getAttribute(attr), attr);
                    }}
                }}
            }}
            if ({is_touch}) {{
                for (const btn of document.querySelectorAll('button, input')) {{
                    const r = btn.getBoundingClientRect();
                    if (r.width > 0 && r.height > 0 && r.height < 37.5) {{
                        errs.push(`smallCtrl(${{btn.id || btn.className}}:${{r.width.toFixed(0)}}x${{r.height.toFixed(1)}})`);
                    }}
                }}
            }}
            if ({expect_ai_empty}) {{
                if (document.querySelector('.ai-answer-card')) {{
                    errs.push('aiAnswerCardPresentInEmpty');
                }}
                if (!document.getElementById('ai-empty-prompt')) {{
                    errs.push('aiEmptyPromptMissing');
                }}
            }}
            if ({expect_ai_populated}) {{
                if (!document.querySelector('.ai-answer-card')) {{
                    errs.push('aiAnswerCardMissingInPopulated');
                }}
                if (document.getElementById('ai-empty-prompt')) {{
                    errs.push('aiEmptyPromptPresentInPopulated');
                }}
            }}
            return errs.length === 0 ? `OK|${{ch}}x${{cw}}|scroll=${{sh}}x${{sw}}` : `FAIL|${{ch}}x${{cw}}|${{errs.join(',')}}`;
        }})();"#
    );
    for attempt in 0..2 {
        match dioxus::document::eval(&js).join::<String>().await {
            Ok(res) if res.starts_with("OK|") => {
                println!("AUDIT PASS [{label}]: {res}");
                return true;
            }
            Ok(res) => {
                eprintln!("AUDIT FAIL [{label}]: {res}");
                return false;
            }
            Err(err) if attempt == 0 => {
                tokio::time::sleep(Duration::from_millis(80)).await;
                let _ = err;
            }
            Err(err) => {
                eprintln!("AUDIT ERR  [{label}]: {err:?}");
                return false;
            }
        }
    }
    false
}

async fn run_layout_audit(ctx: &mut state::AppContext, viewport: AuditViewport) -> bool {
    let is_touch = viewport.is_touch_pi();
    tokio::time::sleep(Duration::from_millis(450)).await;
    ctx.dispatch(BackendCommand::SetAutoSpeakText(false));
    tokio::time::sleep(Duration::from_millis(80)).await;
    let mut all_ok = true;

    let combos: &[(&str, BackendCommand, bool)] = &[
        ("Start", BackendCommand::Navigate(AppScreen::Start), false),
        ("Kids", BackendCommand::SelectAge(AgeGroup::Kids), true),
        ("Youth", BackendCommand::SelectAge(AgeGroup::Youth), true),
        ("Adult", BackendCommand::SelectAge(AgeGroup::Adult), true),
    ];

    for (name, nav_cmd, expect_kural) in combos {
        ctx.dispatch(nav_cmd.clone());
        if *name == "Adult" {
            ctx.dispatch(BackendCommand::OpenKural(395));
            ctx.dispatch(BackendCommand::SelectCommentary(Scholar::Parimel));
        } else if *name == "Kids" || *name == "Youth" {
            ctx.dispatch(BackendCommand::OpenKural(1));
        }
        for (lang_lbl, lang) in [("ta", Language::Tamil), ("en", Language::English)] {
            ctx.dispatch(BackendCommand::SetLanguage(lang));
            for (theme_lbl, theme) in [("dark", Theme::Dark), ("light", Theme::Light)] {
                ctx.dispatch(BackendCommand::SetTheme(theme));
                ctx.pi_compact_tab.set(CompactTabHint::Verse);
                for _ in 0..40 {
                    let ready = {
                        let s = ctx.snapshot.peek();
                        s.prefs.lang == lang && s.prefs.theme == theme
                    };
                    if ready {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                let expected_html_lang = match lang {
                    Language::Tamil => "ta",
                    Language::English => "en",
                };
                let _ = dioxus::document::eval(&format!(
                    "document.documentElement.lang = '{expected_html_lang}';"
                ))
                .join::<()>()
                .await;
                let label = format!("{name}/{lang_lbl}/{theme_lbl}");
                all_ok &= check_dom_state(&label, viewport, *expect_kural).await;
            }
        }
    }

    // Practice screen across both languages & themes, plus ExitPractice restore check
    ctx.dispatch(BackendCommand::SetAutoSpeakText(false));
    ctx.dispatch(BackendCommand::SelectAge(AgeGroup::Kids));
    ctx.dispatch(BackendCommand::OpenKural(1));
    tokio::time::sleep(Duration::from_millis(60)).await;
    ctx.dispatch(BackendCommand::EnterPractice);
    for _ in 0..40 {
        if ctx.snapshot.peek().screen == AppScreen::Practice {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    for (lang_lbl, lang) in [("ta", Language::Tamil), ("en", Language::English)] {
        ctx.dispatch(BackendCommand::SetLanguage(lang));
        for (theme_lbl, theme) in [("dark", Theme::Dark), ("light", Theme::Light)] {
            ctx.dispatch(BackendCommand::SetTheme(theme));
            for _ in 0..40 {
                let ready = {
                    let s = ctx.snapshot.peek();
                    s.prefs.lang == lang
                        && s.prefs.theme == theme
                        && s.screen == AppScreen::Practice
                };
                if ready {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            let expected_html_lang = match lang {
                Language::Tamil => "ta",
                Language::English => "en",
            };
            let _ = dioxus::document::eval(&format!(
                "document.documentElement.lang = '{expected_html_lang}';"
            ))
            .join::<()>()
            .await;
            let label = format!("Practice/{lang_lbl}/{theme_lbl}");
            all_ok &= check_dom_state(&label, viewport, false).await;
        }
    }
    ctx.dispatch(BackendCommand::ExitPractice);
    for _ in 0..40 {
        if ctx.snapshot.peek().screen == AppScreen::Kids {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    if is_touch {
        ctx.dispatch(BackendCommand::SetLanguage(Language::Tamil));
        ctx.dispatch(BackendCommand::SetTheme(Theme::Dark));
        ctx.dispatch(BackendCommand::SelectAge(AgeGroup::Youth));
        ctx.dispatch(BackendCommand::OpenKural(1));
        for tab in [CompactTabHint::Analysis, CompactTabHint::Quiz] {
            ctx.pi_compact_tab.set(tab);
            all_ok &= check_dom_state(&format!("Youth/tab/{tab:?}"), viewport, false).await;
        }

        ctx.dispatch(BackendCommand::SelectAge(AgeGroup::Adult));
        ctx.dispatch(BackendCommand::OpenKural(395));
        ctx.dispatch(BackendCommand::SelectCommentary(Scholar::Parimel));
        for tab in [CompactTabHint::Commentary, CompactTabHint::Study] {
            ctx.pi_compact_tab.set(tab);
            all_ok &= check_dom_state(&format!("Adult/tab/{tab:?}"), viewport, false).await;
        }

        ctx.dispatch(BackendCommand::SelectAge(AgeGroup::Kids));
        ctx.dispatch(BackendCommand::OpenKural(1));
        for modal in [ModalKind::KidsStory, ModalKind::KidsWordGame] {
            ctx.dispatch(BackendCommand::OpenModal(modal));
            all_ok &= check_dom_state(&format!("Modal/{modal:?}"), viewport, false).await;
        }
        ctx.dispatch(BackendCommand::SelectAge(AgeGroup::Youth));
        for modal in [ModalKind::YouthQuiz, ModalKind::YouthDeepDive] {
            ctx.dispatch(BackendCommand::OpenModal(modal));
            all_ok &= check_dom_state(&format!("Modal/{modal:?}"), viewport, false).await;
        }
        ctx.dispatch(BackendCommand::OpenModal(ModalKind::Search {
            initial_tab: SearchTab::Divisions,
        }));
        all_ok &= check_dom_state("Modal/Search/Divisions", viewport, false).await;
        ctx.dispatch(BackendCommand::CloseModal);
    }

    // Verify Text-to-Voice + Voice Replay modals on EVERY viewport tier (Desktop, 7", 7" HD, 3.5").
    ctx.dispatch(BackendCommand::SetLanguage(Language::Tamil));
    ctx.dispatch(BackendCommand::SetTheme(Theme::Dark));
    ctx.dispatch(BackendCommand::SelectAge(AgeGroup::Youth));
    ctx.dispatch(BackendCommand::OpenKural(1));
    ctx.dispatch(BackendCommand::SetAutoSpeakText(false));
    ctx.dispatch(BackendCommand::OpenModal(ModalKind::AiChat {
        seed_kural: Some(1),
    }));
    for _ in 0..20 {
        if matches!(ctx.snapshot.peek().modal, Some(ModalKind::AiChat { .. })) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    tokio::time::sleep(Duration::from_millis(80)).await;
    all_ok &= check_dom_state("Modal/AiChat/Empty", viewport, false).await;

    ctx.dispatch(BackendCommand::AskAiQuestion {
        query: "அறம் என்றால் என்ன?".to_string(),
        seed_kural: Some(1),
    });
    for _ in 0..25 {
        if ctx.ai_answer.peek().is_some() || ctx.toast.peek().is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
    tokio::time::sleep(Duration::from_millis(120)).await;
    if ctx.ai_answer.peek().is_none() {
        ctx.dispatch(BackendCommand::CloseModal);
        tokio::time::sleep(Duration::from_millis(40)).await;
        ctx.dispatch(BackendCommand::OpenModal(ModalKind::AiChat {
            seed_kural: Some(1),
        }));
        for _ in 0..20 {
            if matches!(ctx.snapshot.peek().modal, Some(ModalKind::AiChat { .. })) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        ctx.ai_answer.set(Some(kural_core::GroundedAnswer {
            answer_ta: "அறம் எண்ணத்தைத் தூய்மையாக்கும்.".to_string(),
            answer_en: "Virtue keeps thought pure.".to_string(),
            cited_kurals: Vec::new(),
            kb_hits: Vec::new(),
            out_of_scope: false,
            latency_ms: 12,
        }));
    }
    let mut audited = ctx.snapshot.peek().as_ref().clone();
    audited.ai_stage = kural_core::AiTurnStage::Idle;
    audited.pending_ai_query = None;
    audited.playback_status = kural_core::AudioPlaybackStatus::Completed;
    audited.can_replay_tts = true;
    audited.can_replay_voice_turn = true;
    audited.recent_voice_turns = vec![VoiceTurnSummary {
        id: 1,
        user_text: "அறம் என்றால் என்ன?".to_string(),
        ai_text: "அறம் எண்ணத்தைத் தூய்மையாக்கும்.".to_string(),
        lang: Language::Tamil,
        has_user_audio: true,
        has_ai_audio: true,
        cited_kurals: vec![1],
    }];
    ctx.snapshot.set(Arc::new(audited));
    all_ok &= check_dom_state("Modal/AiChat/VoiceTurn", viewport, false).await;

    ctx.dispatch(BackendCommand::OpenModal(ModalKind::Search {
        initial_tab: SearchTab::Query,
    }));
    ctx.dispatch(BackendCommand::SubmitTextSearch {
        query: "virtue".to_string(),
        division_id: None,
    });
    all_ok &= check_dom_state("Modal/Search/Query", viewport, false).await;
    ctx.dispatch(BackendCommand::CloseModal);
    ctx.dispatch(BackendCommand::SetAutoSpeakText(true));

    all_ok
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;

    fn collect_text_files(dir: &Path, out: &mut Vec<PathBuf>) {
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    collect_text_files(&path, out);
                } else if matches!(
                    path.extension().and_then(|s| s.to_str()),
                    Some("rs" | "css" | "html" | "toml")
                ) {
                    out.push(path);
                }
            }
        }
    }

    #[test]
    fn cli_flags_and_viewport_mode_resolve_deterministically() {
        let opts = parse_cli_args(["kural-app", "--pi-preview", "--config", "custom.toml"])
            .expect("parse flags");
        assert!(opts.pi_preview);
        assert!(!opts.pi7_preview);
        assert!(!opts.pi7_hd_preview);
        assert!(!opts.kiosk);
        assert_eq!(opts.config.as_deref(), Some(Path::new("custom.toml")));
        assert_eq!(effective_viewport_mode("desktop", &opts), "pi_preview");

        let pi7 = parse_cli_args(["kural-app", "--pi7-preview"]).unwrap();
        assert_eq!(effective_viewport_mode("desktop", &pi7), "pi7_preview");

        let calib = parse_cli_args([
            "raspi-thiruvalluvar",
            "--config",
            "c.toml",
            "--calibrate-age",
            "--count",
            "5",
            "--expect",
            "adult",
        ])
        .unwrap();
        assert!(calib.calibrate_age);
        assert_eq!(calib.config.as_deref(), Some(Path::new("c.toml")));
        assert_eq!(calib.calibrate_args, ["--count", "5", "--expect", "adult"]);
        assert!(
            !parse_cli_args(["raspi-thiruvalluvar"])
                .unwrap()
                .calibrate_age
        );
        assert_eq!(AuditViewport::from_mode("pi7_preview"), AuditViewport::Pi7);

        let pi7_hd = parse_cli_args(["kural-app", "--pi7-hd-preview"]).unwrap();
        assert_eq!(
            effective_viewport_mode("desktop", &pi7_hd),
            "pi7_hd_preview"
        );
        assert_eq!(
            AuditViewport::from_mode("pi7_hd_preview"),
            AuditViewport::Pi7Hd
        );

        let kiosk = parse_cli_args(["kural-app", "--pi-preview", "--kiosk"]).unwrap();
        assert_eq!(effective_viewport_mode("desktop", &kiosk), "kiosk");
        assert!(parse_cli_args(["kural-app", "--unknown"]).is_err());

        let help = parse_cli_args(["raspi-thiruvalluvar", "--help"]).unwrap();
        assert!(help.show_help);
        let ver = parse_cli_args(["raspi-thiruvalluvar", "--version"]).unwrap();
        assert!(ver.show_version);
        #[cfg(feature = "desktop")]
        assert!(load_window_icon().is_some());
    }

    #[test]
    fn app_identity_metadata_matches_raspi_thiruvalluvar() {
        assert_eq!(APP_NAME, "Raspi Thiruvalluvar");
        assert_eq!(APP_BINARY_NAME, "raspi-thiruvalluvar");
        assert!(USAGE_TEXT.contains("raspi-thiruvalluvar"));
    }

    #[cfg(feature = "desktop")]
    #[test]
    fn connected_screen_classification_matches_tri_display_tiers() {
        assert_eq!(logical_monitor_size(480, 320, 1.0), (480.0, 320.0));
        assert_eq!(logical_monitor_size(2560, 1440, 2.0), (1280.0, 720.0));
        assert_eq!(logical_monitor_size(800, 480, 0.0), (800.0, 480.0));

        assert_eq!(
            classify_connected_screen(480.0, 320.0),
            ConnectedScreenTier::Pi35Lcd
        );
        assert_eq!(
            classify_connected_screen(560.0, 380.0),
            ConnectedScreenTier::Pi35Lcd
        );
        assert_eq!(
            classify_connected_screen(800.0, 480.0),
            ConnectedScreenTier::Pi7Lcd
        );
        assert_eq!(
            classify_connected_screen(1024.0, 600.0),
            ConnectedScreenTier::Pi7Lcd
        );
        assert_eq!(
            classify_connected_screen(1280.0, 720.0),
            ConnectedScreenTier::Desktop
        );
        assert_eq!(
            classify_connected_screen(1920.0, 1080.0),
            ConnectedScreenTier::Desktop
        );

        let default_cli = parse_cli_args(["raspi-thiruvalluvar"]).unwrap();
        assert!(should_auto_adapt_screen("desktop", &default_cli));
        assert!(!should_auto_adapt_screen("kiosk", &default_cli));

        let pi_flag = parse_cli_args(["raspi-thiruvalluvar", "--pi7-preview"]).unwrap();
        assert!(!should_auto_adapt_screen("desktop", &pi_flag));

        let verify_flag = parse_cli_args(["raspi-thiruvalluvar", "--verify-layout"]).unwrap();
        assert!(!should_auto_adapt_screen("desktop", &verify_flag));
    }

    #[test]
    fn kural_app_contains_zero_external_http_urls() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files = Vec::new();
        collect_text_files(&root.join("src"), &mut files);
        collect_text_files(&root.join("assets"), &mut files);
        assert!(!files.is_empty());

        let http_scheme = ["http", "://"].concat();
        let https_scheme = ["https", "://"].concat();
        for file in files {
            let content = fs::read_to_string(&file).expect("read text file");
            for (idx, line) in content.lines().enumerate() {
                if (line.contains(&http_scheme) || line.contains(&https_scheme))
                    && !line.contains("http://www.w3.org/2000/svg")
                {
                    panic!(
                        "external URL found in {} line {}: {}",
                        file.display(),
                        idx + 1,
                        line.trim()
                    );
                }
            }
        }
    }

    mod dom_purity_tests {
        use super::*;
        use crate::components::adult_screen::AdultScreen;
        use crate::components::kids_screen::KidsScreen;
        use crate::components::modals::ModalHost;
        use crate::components::start_screen::StartScreen;
        use crate::components::voice_hud::VoiceHud;
        use crate::components::youth_screen::YouthScreen;
        use crate::copy::{has_ascii_latin, has_tamil_unicode};
        use crate::state::{AppContext, KidsGameEval, ToastBanner, YouthQuizEval};
        use dioxus::dioxus_core::{
            AttributeValue, ElementId, Template, TemplateAttribute, TemplateNode, VirtualDom,
            WriteMutations,
        };
        use kural_core::{
            ActiveFilter, AgeDetection, AgeOutcome, AiTurnStage, AudioPlaybackStatus, AudioState,
            BookmarkEntry, GroundedAnswer, KuralSummary, RetryReason, SearchHit, SearchMatchKind,
            SearchOutcome, UiSnapshot,
        };
        use std::collections::HashMap;
        use std::time::{SystemTime, UNIX_EPOCH};

        #[derive(Clone, Debug, Default)]
        struct DomNode {
            tag: String,
            text: Option<String>,
            attrs: HashMap<String, String>,
            children: Vec<usize>,
        }

        struct DomCollector {
            nodes: Vec<DomNode>,
            id_map: HashMap<usize, usize>,
            stack: Vec<usize>,
        }

        impl DomCollector {
            fn new() -> Self {
                let root = DomNode {
                    tag: "root".to_string(),
                    ..Default::default()
                };
                let mut id_map = HashMap::new();
                id_map.insert(0, 0);
                Self {
                    nodes: vec![root],
                    id_map,
                    stack: Vec::new(),
                }
            }

            fn alloc(&mut self, node: DomNode) -> usize {
                let idx = self.nodes.len();
                self.nodes.push(node);
                idx
            }

            fn build_template_node(&mut self, tnode: &TemplateNode) -> usize {
                match tnode {
                    TemplateNode::Element {
                        tag,
                        attrs,
                        children,
                        ..
                    } => {
                        let mut attr_map = HashMap::new();
                        for a in *attrs {
                            if let TemplateAttribute::Static { name, value, .. } = a {
                                attr_map.insert((*name).to_string(), (*value).to_string());
                            }
                        }
                        let child_indices: Vec<usize> = children
                            .iter()
                            .map(|c| self.build_template_node(c))
                            .collect();
                        self.alloc(DomNode {
                            tag: (*tag).to_string(),
                            text: None,
                            attrs: attr_map,
                            children: child_indices,
                        })
                    }
                    TemplateNode::Text { text } => self.alloc(DomNode {
                        tag: "#text".to_string(),
                        text: Some((*text).to_string()),
                        attrs: HashMap::new(),
                        children: Vec::new(),
                    }),
                    TemplateNode::Dynamic { .. } => self.alloc(DomNode {
                        tag: "#placeholder".to_string(),
                        text: None,
                        attrs: HashMap::new(),
                        children: Vec::new(),
                    }),
                }
            }

            fn walk_path(&self, root_idx: usize, path: &[u8]) -> usize {
                let mut cur = root_idx;
                for &seg in path {
                    cur = self.nodes[cur].children[usize::from(seg)];
                }
                cur
            }

            fn find_parent_of(&self, target: usize) -> Option<(usize, usize)> {
                for (p_idx, node) in self.nodes.iter().enumerate() {
                    if let Some(pos) = node.children.iter().position(|&c| c == target) {
                        return Some((p_idx, pos));
                    }
                }
                None
            }

            fn collect_violations(&self, lang: Language) -> Vec<String> {
                let mut out = Vec::new();
                self.walk_check(0, false, lang, &mut out);
                out
            }

            fn walk_check(
                &self,
                idx: usize,
                ignored_subtree: bool,
                lang: Language,
                out: &mut Vec<String>,
            ) {
                let node = &self.nodes[idx];
                let is_toggle = node.attrs.get("id").is_some_and(|id| id == "lang-toggle");
                let is_exempt = node
                    .attrs
                    .get("data-script-exempt")
                    .is_some_and(|v| v == "true");
                let is_hidden = node
                    .attrs
                    .get("class")
                    .is_some_and(|c| c.split_whitespace().any(|tok| tok == "hidden"));
                let skip = ignored_subtree
                    || is_toggle
                    || is_exempt
                    || is_hidden
                    || node.tag == "script"
                    || node.tag == "style";
                if skip {
                    return;
                }

                let check_val = |val: &str, src: &str, out: &mut Vec<String>| {
                    let t = val.trim();
                    if t.is_empty() {
                        return;
                    }
                    match lang {
                        Language::English => {
                            if has_tamil_unicode(t) {
                                out.push(format!("EN Tamil leak ({src}): {t}"));
                            }
                        }
                        Language::Tamil => {
                            if has_ascii_latin(t) {
                                out.push(format!("TA ASCII leak ({src}): {t}"));
                            }
                        }
                    }
                };

                if let Some(text) = &node.text {
                    check_val(text, "text", out);
                }
                for attr in ["aria-label", "title", "alt", "placeholder"] {
                    if let Some(val) = node.attrs.get(attr) {
                        check_val(val, attr, out);
                    }
                }
                for &child in &node.children {
                    self.walk_check(child, false, lang, out);
                }
            }

            fn collect_all_text(&self) -> String {
                let mut buf = String::new();
                self.collect_text_rec(0, false, &mut buf);
                buf
            }

            fn collect_text_rec(&self, idx: usize, skip_toggle: bool, buf: &mut String) {
                let node = &self.nodes[idx];
                if skip_toggle && node.attrs.get("id").is_some_and(|id| id == "lang-toggle") {
                    return;
                }
                if let Some(t) = &node.text {
                    buf.push_str(t);
                    buf.push('\n');
                }
                for &c in &node.children {
                    self.collect_text_rec(c, skip_toggle, buf);
                }
            }

            fn collect_text_without_toggle(&self) -> String {
                let mut buf = String::new();
                self.collect_text_rec(0, true, &mut buf);
                buf
            }

            fn find_by_id(&self, target_id: &str) -> Option<&DomNode> {
                self.nodes
                    .iter()
                    .find(|n| n.attrs.get("id").is_some_and(|id| id == target_id))
            }

            fn node_text(&self, target_id: &str) -> Option<String> {
                let idx = self
                    .nodes
                    .iter()
                    .position(|n| n.attrs.get("id").is_some_and(|id| id == target_id))?;
                let mut buf = String::new();
                self.collect_text_rec(idx, false, &mut buf);
                Some(buf)
            }
        }

        impl WriteMutations for DomCollector {
            fn append_children(&mut self, id: ElementId, m: usize) {
                let split = self.stack.len().saturating_sub(m);
                let children = self.stack.split_off(split);
                let parent_idx = self.id_map[&id.0];
                self.nodes[parent_idx].children.extend(children);
            }

            fn assign_node_id(&mut self, path: &'static [u8], id: ElementId) {
                let top = *self.stack.last().expect("stack top for assign_node_id");
                let target = self.walk_path(top, path);
                self.id_map.insert(id.0, target);
            }

            fn create_placeholder(&mut self, id: ElementId) {
                let idx = self.alloc(DomNode {
                    tag: "#placeholder".to_string(),
                    ..Default::default()
                });
                self.id_map.insert(id.0, idx);
                self.stack.push(idx);
            }

            fn create_text_node(&mut self, value: &str, id: ElementId) {
                let idx = self.alloc(DomNode {
                    tag: "#text".to_string(),
                    text: Some(value.to_string()),
                    ..Default::default()
                });
                self.id_map.insert(id.0, idx);
                self.stack.push(idx);
            }

            fn load_template(&mut self, template: Template, index: usize, id: ElementId) {
                let root = self.build_template_node(&template.roots[index]);
                self.id_map.insert(id.0, root);
                self.stack.push(root);
            }

            fn replace_node_with(&mut self, id: ElementId, m: usize) {
                let split = self.stack.len().saturating_sub(m);
                let new_nodes = self.stack.split_off(split);
                let target = self.id_map[&id.0];
                if let Some((parent, pos)) = self.find_parent_of(target) {
                    self.nodes[parent].children.splice(pos..=pos, new_nodes);
                }
            }

            fn replace_placeholder_with_nodes(&mut self, path: &'static [u8], m: usize) {
                let split = self.stack.len().saturating_sub(m);
                let new_nodes = self.stack.split_off(split);
                let top = *self
                    .stack
                    .last()
                    .expect("stack top for replace_placeholder");
                let target = self.walk_path(top, path);
                if let Some((parent, pos)) = self.find_parent_of(target) {
                    self.nodes[parent].children.splice(pos..=pos, new_nodes);
                }
            }

            fn insert_nodes_after(&mut self, id: ElementId, m: usize) {
                let split = self.stack.len().saturating_sub(m);
                let new_nodes = self.stack.split_off(split);
                let target = self.id_map[&id.0];
                if let Some((parent, pos)) = self.find_parent_of(target) {
                    self.nodes[parent]
                        .children
                        .splice(pos + 1..pos + 1, new_nodes);
                }
            }

            fn insert_nodes_before(&mut self, id: ElementId, m: usize) {
                let split = self.stack.len().saturating_sub(m);
                let new_nodes = self.stack.split_off(split);
                let target = self.id_map[&id.0];
                if let Some((parent, pos)) = self.find_parent_of(target) {
                    self.nodes[parent].children.splice(pos..pos, new_nodes);
                }
            }

            fn set_attribute(
                &mut self,
                name: &'static str,
                _ns: Option<&'static str>,
                value: &AttributeValue,
                id: ElementId,
            ) {
                let target = self.id_map[&id.0];
                match value {
                    AttributeValue::Text(s) => {
                        self.nodes[target].attrs.insert(name.to_string(), s.clone());
                    }
                    AttributeValue::None => {
                        self.nodes[target].attrs.remove(name);
                    }
                    _ => {}
                }
            }

            fn set_node_text(&mut self, value: &str, id: ElementId) {
                let target = self.id_map[&id.0];
                self.nodes[target].text = Some(value.to_string());
            }

            fn create_event_listener(&mut self, _name: &'static str, _id: ElementId) {}
            fn remove_event_listener(&mut self, _name: &'static str, _id: ElementId) {}

            fn remove_node(&mut self, id: ElementId) {
                let target = self.id_map[&id.0];
                if let Some((parent, pos)) = self.find_parent_of(target) {
                    self.nodes[parent].children.remove(pos);
                }
            }

            fn push_root(&mut self, id: ElementId) {
                self.stack.push(self.id_map[&id.0]);
            }
        }

        #[derive(Clone)]
        struct TestRenderProps {
            backend: BackendHandle,
            snap: Arc<UiSnapshot>,
            toast: Option<ToastBanner>,
            age_result: Option<AgeOutcome>,
            search_outcome: Option<SearchOutcome>,
            ai_answer: Option<GroundedAnswer>,
            kids_eval: Option<KidsGameEval>,
            youth_eval: Option<YouthQuizEval>,
        }

        impl PartialEq for TestRenderProps {
            fn eq(&self, _other: &Self) -> bool {
                false
            }
        }

        #[component]
        fn TestHarness(cfg: TestRenderProps) -> Element {
            let boot = BootContext {
                backend: cfg.backend.clone(),
                toast_duration_ms: 1500,
                audit_viewport: AuditViewport::Desktop,
                verify_layout: true,
                e2e_port: None,
                auto_adapt_screen: false,
            };
            let screen = cfg.snap.screen;
            let ctx = AppContext {
                backend: use_signal(|| cfg.backend.clone()),
                snapshot: use_signal(|| cfg.snap.clone()),
                rms: use_signal(|| 0.35_f32),
                toast: use_signal(|| cfg.toast.clone()),
                age_result: use_signal(|| cfg.age_result.clone()),
                search_outcome: use_signal(|| cfg.search_outcome.clone()),
                ai_answer: use_signal(|| cfg.ai_answer.clone()),
                kids_game_eval: use_signal(|| cfg.kids_eval.clone()),
                youth_quiz_eval: use_signal(|| cfg.youth_eval.clone()),
                last_kids_choice: use_signal(|| Some(0_u8)),
                last_youth_choice: use_signal(|| Some(0_u8)),
                pi_compact_tab: use_signal(|| CompactTabHint::Verse),
            };
            use_context_provider(|| boot);
            use_context_provider(|| ctx);
            rsx! {
                match screen {
                    AppScreen::Start => rsx! { StartScreen {} },
                    AppScreen::Kids => rsx! { KidsScreen {} },
                    AppScreen::Youth => rsx! { YouthScreen {} },
                    AppScreen::Adult => rsx! { AdultScreen {} },
                    AppScreen::Practice => rsx! { PracticeScreen {} },
                }
                ModalHost {}
                VoiceHud {}
            }
        }

        fn render_dom(props: TestRenderProps) -> DomCollector {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("tokio runtime");
            let local = tokio::task::LocalSet::new();
            local.block_on(&rt, async move {
                let mut vdom =
                    VirtualDom::new_with_props(TestHarness, TestHarnessProps { cfg: props });
                let mut collector = DomCollector::new();
                vdom.rebuild(&mut collector);
                collector
            })
        }

        fn start_test_backend() -> (BackendHandle, PathBuf) {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let tmp_dir = std::env::temp_dir()
                .join(format!("kural_app_purity_{}_{nanos}", std::process::id()));
            fs::create_dir_all(&tmp_dir).expect("create temp dir");
            let mut cfg = AppConfig::default();
            cfg.paths.kural_db =
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/thirukkural.db");
            cfg.paths.user_state_db = tmp_dir.join("user_state.db");
            cfg.paths.models_dir = tmp_dir.join("empty_models");
            cfg.audio.gpio_button_enabled = false;
            cfg.telemetry.trace_enabled = false;
            cfg.governance.verify_manifest_on_startup = false;
            cfg.ai.llm_auto_spawn = false;
            cfg.ai.reranker_enabled = false;
            let handle = BackendHandle::start(cfg).expect("start test backend");
            (handle, tmp_dir)
        }

        fn fetch_kural_sync(backend: &BackendHandle, num: u16) -> kural_core::FullKural {
            let rx = backend.subscribe_snapshot();
            backend.dispatch(BackendCommand::OpenKural(num));
            for _ in 0..80 {
                let s = backend.current_snapshot();
                if s.current_kural.kural.number == num {
                    return s.current_kural.clone();
                }
                std::thread::sleep(Duration::from_millis(10));
                let _ = rx.has_changed();
            }
            backend.current_snapshot().current_kural.clone()
        }

        #[test]
        fn rendered_dom_enforces_strict_script_purity_across_all_views_modals_and_hud() {
            let (backend, tmp_dir) = start_test_backend();
            let k1 = fetch_kural_sync(&backend, 1);
            let k135 = fetch_kural_sync(&backend, 135);
            let k1330 = fetch_kural_sync(&backend, 1330);
            let base_snap = backend.current_snapshot().as_ref().clone();

            let sample_bookmark = BookmarkEntry {
                kural_number: 135,
                preferred_scholar: Scholar::MuVa,
                adhikaram_ta: k135.adhikaram.name_ta.clone(),
                adhikaram_en: k135.adhikaram.name_en.clone(),
                line1_ta: k135.kural.line1_ta.clone(),
                created_at: "2026-12-18".to_string(),
                translation_en: k135.kural.translation_en.clone(),
                couplet_en: k135.kural.couplet_en.clone(),
            };
            let sample_search = SearchOutcome {
                query: "virtue".to_string(),
                did_you_mean: Some("virtuous".to_string()),
                hits: vec![SearchHit {
                    kural: KuralSummary {
                        number: 135,
                        division_id: 1,
                        adhikaram_id: 14,
                        adhikaram_ta: k135.adhikaram.name_ta.clone(),
                        adhikaram_en: k135.adhikaram.name_en.clone(),
                        line1_ta: k135.kural.line1_ta.clone(),
                        line2_ta: k135.kural.line2_ta.clone(),
                        transliteration1: k135.kural.transliteration1.clone(),
                        transliteration2: k135.kural.transliteration2.clone(),
                        translation_en: k135.kural.translation_en.clone(),
                    },
                    match_kind: SearchMatchKind::FullText,
                    score: 0.95,
                }],
            };
            let sample_ai_answer = GroundedAnswer {
                answer_ta: "பொறாமை இல்லாத வாழ்க்கையே உயர்ந்தது என்று குறள் 135 கூறுகிறது.".to_string(),
                answer_en: "Kural 135 teaches that a life free from envy is noble.".to_string(),
                cited_kurals: vec![k135.clone()],
                kb_hits: Vec::new(),
                out_of_scope: false,
                latency_ms: 42,
            };

            // 1. All 8 main screen combinations: (Start, Kids, Youth, Adult) x (Tamil, English)
            for screen in [
                AppScreen::Start,
                AppScreen::Kids,
                AppScreen::Youth,
                AppScreen::Adult,
            ] {
                for lang in [Language::Tamil, Language::English] {
                    let mut snap = base_snap.clone();
                    snap.prefs.lang = lang;
                    snap.screen = screen;
                    snap.current_kural = match screen {
                        AppScreen::Adult => k1330.clone(),
                        AppScreen::Youth => k135.clone(),
                        _ => k1.clone(),
                    };
                    snap.bookmarks = vec![sample_bookmark.clone()];
                    snap.requested_scholar = Scholar::English;
                    snap.effective_scholar = Scholar::English;
                    snap.active_filter = Some(ActiveFilter::Division(1));
                    snap.audio_state = AudioState::Listening;
                    snap.playback_status = AudioPlaybackStatus::Completed;
                    snap.can_replay_tts = true;

                    let age_result = if screen == AppScreen::Start {
                        Some(AgeOutcome::Detected(AgeDetection {
                            age: AgeGroup::Youth,
                            confidence: 0.54,
                            low_confidence: true,
                            f0_hz: 162.0,
                            formant_dispersion_hz: 1120.0,
                            vtl_cm: 15.1,
                            latency_ms: 12,
                        }))
                    } else {
                        None
                    };
                    let toast = Some(ToastBanner {
                        text_ta: "அறிவிப்பு தயார்".to_string(),
                        text_en: "Ready offline".to_string(),
                        is_error: false,
                    });

                    let dom = render_dom(TestRenderProps {
                        backend: backend.clone(),
                        snap: Arc::new(snap),
                        toast,
                        age_result,
                        search_outcome: None,
                        ai_answer: None,
                        kids_eval: None,
                        youth_eval: None,
                    });
                    let leaks = dom.collect_violations(lang);
                    assert!(
                        leaks.is_empty(),
                        "Screen {screen:?} ({lang:?}) had script leaks: {leaks:?}"
                    );

                    let full_text = dom.collect_all_text();
                    if screen == AppScreen::Start {
                        assert!(dom.find_by_id("detect-retry-mic").is_some());
                        assert!(dom.find_by_id("detect-result").is_some());
                    } else {
                        assert!(dom.find_by_id("kural-couplet").is_some());
                        assert!(dom.find_by_id("kural-translit").is_none());
                    }
                    if screen == AppScreen::Adult {
                        let seal = dom.node_text("kural-initial-seal").unwrap_or_default();
                        match lang {
                            Language::English => {
                                let expected = crate::copy::english_opening_letter(&k1330);
                                assert_eq!(seal.trim(), expected);
                                assert!(seal.trim().chars().all(|c| c.is_ascii_uppercase()));
                            }
                            Language::Tamil => assert_eq!(seal.trim(), "ஊ"),
                        }
                        if lang == Language::Tamil {
                            assert!(full_text.contains("பரிமேல்."));
                            assert!(full_text.contains("ஆங்கிலம்"));
                        }
                    }
                    if screen == AppScreen::Kids && lang == Language::Tamil {
                        assert!(full_text.contains("ராஸ்பெரி பை 4பி"));
                    }
                }
            }

            // 2. StartScreen Retry confirmation card in TA & EN
            for lang in [Language::Tamil, Language::English] {
                let mut snap = base_snap.clone();
                snap.prefs.lang = lang;
                snap.screen = AppScreen::Start;
                let dom = render_dom(TestRenderProps {
                    backend: backend.clone(),
                    snap: Arc::new(snap),
                    toast: None,
                    age_result: Some(AgeOutcome::Retry(RetryReason::TooNoisy)),
                    search_outcome: None,
                    ai_answer: None,
                    kids_eval: None,
                    youth_eval: None,
                });
                let leaks = dom.collect_violations(lang);
                assert!(leaks.is_empty(), "Start Retry ({lang:?}) leaked: {leaks:?}");
                assert!(dom.find_by_id("detect-retry-mic").is_some());
            }

            // 3. All 6 Modals + AiChat live stages across TA & EN
            let modal_cases: Vec<(AppScreen, ModalKind, Option<AiTurnStage>, bool)> = vec![
                (
                    AppScreen::Youth,
                    ModalKind::Search {
                        initial_tab: SearchTab::Query,
                    },
                    None,
                    false,
                ),
                (
                    AppScreen::Adult,
                    ModalKind::Search {
                        initial_tab: SearchTab::Divisions,
                    },
                    None,
                    false,
                ),
                (
                    AppScreen::Youth,
                    ModalKind::AiChat {
                        seed_kural: Some(135),
                    },
                    Some(AiTurnStage::Idle),
                    false,
                ),
                (
                    AppScreen::Youth,
                    ModalKind::AiChat {
                        seed_kural: Some(135),
                    },
                    Some(AiTurnStage::Listening),
                    false,
                ),
                (
                    AppScreen::Youth,
                    ModalKind::AiChat {
                        seed_kural: Some(135),
                    },
                    Some(AiTurnStage::Capturing),
                    false,
                ),
                (
                    AppScreen::Youth,
                    ModalKind::AiChat {
                        seed_kural: Some(135),
                    },
                    Some(AiTurnStage::Transcribing),
                    false,
                ),
                (
                    AppScreen::Youth,
                    ModalKind::AiChat {
                        seed_kural: Some(135),
                    },
                    Some(AiTurnStage::Searching),
                    false,
                ),
                (
                    AppScreen::Youth,
                    ModalKind::AiChat {
                        seed_kural: Some(135),
                    },
                    Some(AiTurnStage::Thinking),
                    false,
                ),
                (
                    AppScreen::Youth,
                    ModalKind::AiChat {
                        seed_kural: Some(135),
                    },
                    Some(AiTurnStage::Idle),
                    true,
                ),
                (AppScreen::Kids, ModalKind::KidsStory, None, false),
                (AppScreen::Kids, ModalKind::KidsWordGame, None, false),
                (AppScreen::Youth, ModalKind::YouthQuiz, None, false),
                (AppScreen::Youth, ModalKind::YouthDeepDive, None, false),
            ];

            for (screen, modal, stage_opt, with_answer) in modal_cases {
                for lang in [Language::Tamil, Language::English] {
                    let mut snap = base_snap.clone();
                    snap.prefs.lang = lang;
                    snap.screen = screen;
                    snap.modal = Some(modal);
                    snap.current_kural = match screen {
                        AppScreen::Kids => k1.clone(),
                        _ => k135.clone(),
                    };
                    snap.active_filter = Some(ActiveFilter::Division(1));
                    snap.ai_stage = stage_opt.unwrap_or(AiTurnStage::Idle);
                    snap.pending_ai_query =
                        (snap.ai_stage != AiTurnStage::Idle).then(|| match lang {
                            Language::Tamil => "குறள் 135".to_string(),
                            Language::English => "Kural 135".to_string(),
                        });
                    snap.can_replay_voice_turn = with_answer;
                    snap.can_replay_tts = with_answer;
                    snap.playback_status = if with_answer {
                        AudioPlaybackStatus::Completed
                    } else {
                        AudioPlaybackStatus::Idle
                    };
                    snap.recent_voice_turns = if with_answer {
                        vec![VoiceTurnSummary {
                            id: 9,
                            user_text: match lang {
                                Language::Tamil => "குறள் 135 விளக்கம்".to_string(),
                                Language::English => "Explain Kural 135".to_string(),
                            },
                            ai_text: match lang {
                                Language::Tamil => sample_ai_answer.answer_ta.clone(),
                                Language::English => sample_ai_answer.answer_en.clone(),
                            },
                            lang: match lang {
                                Language::Tamil => kural_core::Lang::Tamil,
                                Language::English => kural_core::Lang::English,
                            },
                            has_user_audio: true,
                            has_ai_audio: true,
                            cited_kurals: vec![135],
                        }]
                    } else {
                        Vec::new()
                    };

                    let mut search_outcome = sample_search.clone();
                    if lang == Language::Tamil {
                        search_outcome.query = "அறம்".to_string();
                        search_outcome.did_you_mean = Some("அன்பு".to_string());
                    }

                    let dom = render_dom(TestRenderProps {
                        backend: backend.clone(),
                        snap: Arc::new(snap),
                        toast: None,
                        age_result: None,
                        search_outcome: matches!(modal, ModalKind::Search { .. })
                            .then_some(search_outcome),
                        ai_answer: with_answer.then(|| sample_ai_answer.clone()),
                        kids_eval: Some(KidsGameEval {
                            kural_number: 1,
                            choice_idx: 0,
                            correct: true,
                            correct_idx: 0,
                        }),
                        youth_eval: Some(YouthQuizEval {
                            kural_number: 135,
                            choice_idx: 0,
                            correct: true,
                            correct_idx: 0,
                        }),
                    });

                    let leaks = dom.collect_violations(lang);
                    assert!(
                        leaks.is_empty(),
                        "Modal {modal:?} stage={stage_opt:?} ans={with_answer} ({lang:?}) leaked: {leaks:?}"
                    );

                    if matches!(
                        modal,
                        ModalKind::Search {
                            initial_tab: SearchTab::Query
                        }
                    ) {
                        assert!(dom.find_by_id("search-div-filter-chip").is_some());
                    }
                    if matches!(modal, ModalKind::AiChat { .. }) {
                        match (stage_opt, with_answer) {
                            (Some(AiTurnStage::Idle), false) => {
                                assert!(dom.find_by_id("ai-empty-prompt").is_some());
                                assert!(dom.find_by_id("ai-live-stage").is_none());
                            }
                            (Some(s), false) if s != AiTurnStage::Idle => {
                                assert!(dom.find_by_id("ai-live-stage").is_some());
                                assert!(dom.find_by_id("ai-empty-prompt").is_none());
                            }
                            _ => {}
                        }
                    }
                    if matches!(modal, ModalKind::KidsWordGame) && lang == Language::English {
                        let txt = dom.collect_text_without_toggle();
                        assert!(txt.contains("Choose the matching English meaning"));
                        assert!(!has_tamil_unicode(&txt));
                    }
                }
            }

            // 4. Isolated Practice / பயிற்சி screen (Kids & Adult tiers, TA & EN, feedback + story)
            for tier in [AgeGroup::Kids, AgeGroup::Adult] {
                for lang in [Language::Tamil, Language::English] {
                    let mut snap = base_snap.clone();
                    snap.prefs.lang = lang;
                    snap.screen = AppScreen::Practice;
                    snap.practice = Some(kural_core::PracticeSessionSnapshot {
                        caller_screen: AppScreen::from(tier),
                        age_tier: tier,
                        stage: kural_core::PracticeStage::AskAnother,
                        recite_lang: lang,
                        target_kural_number: Some(1),
                        target_couplet_line1: match lang {
                            Language::Tamil => k1.kural.line1_ta.clone(),
                            Language::English => k1.kural.couplet_en.clone(),
                        },
                        target_couplet_line2: match lang {
                            Language::Tamil => k1.kural.line2_ta.clone(),
                            Language::English => String::new(),
                        },
                        target_meaning: match lang {
                            Language::Tamil => k1.kural.meaning_mu_va.clone(),
                            Language::English => k1.kural.translation_en.clone(),
                        },
                        last_transcript: match lang {
                            Language::Tamil => "அகர முதல".to_string(),
                            Language::English => "As the letter A".to_string(),
                        },
                        diff: Some(kural_core::RecitationDiff {
                            is_correct: false,
                            matched_words: vec![match lang {
                                Language::Tamil => "அகர".to_string(),
                                Language::English => "As".to_string(),
                            }],
                            missing_words: vec![match lang {
                                Language::Tamil => "முதல".to_string(),
                                Language::English => "first".to_string(),
                            }],
                            wrong_words: Vec::new(),
                            extra_words: Vec::new(),
                            accuracy_pct: 50,
                            word_diffs: vec![kural_core::PracticeWordDiff {
                                kind: kural_core::WordDiffKind::Matched,
                                expected: Some(match lang {
                                    Language::Tamil => "அகர".to_string(),
                                    Language::English => "As".to_string(),
                                }),
                                spoken: Some(match lang {
                                    Language::Tamil => "அகர".to_string(),
                                    Language::English => "As".to_string(),
                                }),
                            }],
                        }),
                        prompt_text_ta: "இன்னொரு குறளைச் சொல்ல விரும்புகிறீர்களா?".to_string(),
                        prompt_text_en: "Would you like to recite another Kural?".to_string(),
                        feedback_summary_ta: "ஓப்ஸ்! நீங்கள் 'முதல' என்ற வார்த்தையை விட்டுவிட்டீர்கள்."
                            .to_string(),
                        feedback_summary_en: "Oops! You missed 'first'.".to_string(),
                        story_title: (tier == AgeGroup::Kids).then(|| match lang {
                            Language::Tamil => "கதைத் தலைப்பு".to_string(),
                            Language::English => "Story Title".to_string(),
                        }),
                        story_body: (tier == AgeGroup::Kids).then(|| match lang {
                            Language::Tamil => "சிறிய கதை.".to_string(),
                            Language::English => "A short kind story.".to_string(),
                        }),
                        story_moral: (tier == AgeGroup::Kids).then(|| match lang {
                            Language::Tamil => "நீதி: அன்பு.".to_string(),
                            Language::English => "Moral: Be kind.".to_string(),
                        }),
                        showing_story: tier == AgeGroup::Kids,
                        clarify_attempts: 0,
                        turn_count: 1,
                    });

                    let dom = render_dom(TestRenderProps {
                        backend: backend.clone(),
                        snap: Arc::new(snap),
                        toast: None,
                        age_result: None,
                        search_outcome: None,
                        ai_answer: None,
                        kids_eval: None,
                        youth_eval: None,
                    });
                    let leaks = dom.collect_violations(lang);
                    assert!(
                        leaks.is_empty(),
                        "Practice {tier:?} ({lang:?}) had script leaks: {leaks:?}"
                    );
                    if tier == AgeGroup::Kids {
                        assert!(dom.find_by_id("practice-story-btn").is_some());
                    } else {
                        assert!(dom.find_by_id("practice-story-btn").is_none());
                    }
                    assert!(dom.find_by_id("practice-exit-btn").is_some());
                    assert!(dom.find_by_id("practice-another-btn").is_some());
                }
            }

            backend.shutdown();
            let _ = fs::remove_dir_all(&tmp_dir);
        }
    }

    #[test]
    fn android_write_if_changed_respects_version_sentinel() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "kural_android_sentinel_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let file = dir.join("data/sample.db");

        // Missing sentinel -> initial write always occurs.
        assert!(!asset_sentinel_matches(&dir, ANDROID_ASSET_VERSION));
        assert!(write_if_changed(&file, b"aaaa", false).expect("first write"));
        assert_eq!(std::fs::read(&file).expect("read"), b"aaaa");

        // Write matching sentinel -> same-length asset is skipped.
        write_asset_sentinel(&dir, ANDROID_ASSET_VERSION).expect("write sentinel");
        assert!(asset_sentinel_matches(&dir, ANDROID_ASSET_VERSION));
        assert!(!write_if_changed(&file, b"bbbb", true).expect("skip same len"));
        assert_eq!(std::fs::read(&file).expect("read"), b"aaaa");

        // Matching sentinel + different byte length -> refreshed atomically.
        assert!(write_if_changed(&file, b"cccccc", true).expect("rewrite diff len"));
        assert_eq!(std::fs::read(&file).expect("read"), b"cccccc");

        // Stale sentinel (upgrade) + identical byte length -> MUST refresh!
        write_asset_sentinel(&dir, "0.0.1-old").expect("stale sentinel");
        let version_matches = asset_sentinel_matches(&dir, ANDROID_ASSET_VERSION);
        assert!(!version_matches);
        assert!(write_if_changed(&file, b"dddddd", version_matches).expect("upgrade rewrite"));
        assert_eq!(std::fs::read(&file).expect("read"), b"dddddd");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn android_fallback_config_loads_without_env_or_external_binaries() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("kural_android_cfg_{}_{nanos}", std::process::id()));
        assert!(dir_is_writable(&dir));

        let cands =
            android_storage_candidates(None, Some(PathBuf::from("/")), None, None, Vec::new());
        assert!(
            cands
                .iter()
                .any(|p| p == Path::new("/data/user/0/com.raspi.thiruvalluvar/files"))
        );
        assert!(!cands.iter().any(|p| p == Path::new("/")));
        assert!(cands.iter().any(|p| p.ends_with("raspi-thiruvalluvar")));

        let db_path = dir.join("data/thirukkural.db");
        let user_db_path = dir.join("data/user_state.db");
        let models_dir = dir.join("models");
        std::fs::create_dir_all(dir.join("data")).expect("mkdir data");
        std::fs::write(&db_path, b"placeholder").expect("write db");

        let cfg_toml = render_android_config_toml(&db_path, &user_db_path, &models_dir);
        assert!(cfg_toml.contains(&format!(
            "config_schema_version = \"{}\"",
            kural_core::CONFIG_SCHEMA_VERSION
        )));
        assert!(cfg_toml.contains("llm_auto_spawn = false"));
        assert!(cfg_toml.contains("gpio_button_enabled = false"));
        assert!(cfg_toml.contains("reranker_enabled = false"));
        let cfg_path = dir.join("config.toml");
        std::fs::write(&cfg_path, cfg_toml).expect("write config");

        let cfg = AppConfig::load(Some(&cfg_path)).expect("AppConfig::load should succeed");
        assert!(!cfg.ai.llm_auto_spawn);
        assert!(!cfg.ai.reranker_enabled);
        assert!(!cfg.audio.gpio_button_enabled);
        assert!(!cfg.governance.verify_manifest_on_startup);
        assert_eq!(cfg.paths.kural_db, db_path);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mobile_index_html_has_single_viewport_meta_and_dark_theme() {
        let html = build_mobile_index_html();
        assert_eq!(html.matches("<meta name=\"viewport\"").count(), 1);
        assert!(html.contains("viewport-fit=cover"));
        assert!(html.contains("#0B1412"));
        assert!(html.contains(APP_NAME));
    }
}
