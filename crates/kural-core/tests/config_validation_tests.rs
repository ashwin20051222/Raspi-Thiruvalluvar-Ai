use kural_core::{AppConfig, CoreError};
use std::fs;
use std::path::PathBuf;
use tempfile::TempDir;

#[test]
fn load_honors_kural_config_env_var() {
    if std::env::var_os("KURAL_CONFIG_TEST_CHILD").is_some() {
        let expect_missing = std::env::var_os("KURAL_CONFIG_EXPECT_MISSING").is_some();
        if expect_missing {
            let err = AppConfig::load(None).expect_err("missing KURAL_CONFIG path must fail");
            assert!(
                matches!(err, CoreError::Io { .. }),
                "expected CoreError::Io for missing KURAL_CONFIG, got {err:?}"
            );
            return;
        }

        let cfg = AppConfig::load(None).expect("AppConfig::load(None) must honor KURAL_CONFIG");
        assert!((cfg.audio.master_volume - 0.42).abs() < 1e-6);
        assert_eq!(cfg.audio.voice_loop_max_silence_timeouts, 4);
        assert_eq!(cfg.ai.stt_timeout_ms, 12_345);
        assert_eq!(cfg.ai.tts_timeout_ms, 23_456);
        assert_eq!(cfg.ai.inference_timeout_ms, 6_789);
        assert_eq!(cfg.ui.viewport_mode, "pi7_preview");
        let expected_db = PathBuf::from(
            std::env::var_os("KURAL_EXPECTED_DB").expect("KURAL_EXPECTED_DB env var"),
        );
        assert_eq!(cfg.paths.kural_db, expected_db);
        return;
    }

    let dir = TempDir::new().expect("tempdir");
    let toml_path = dir.path().join("env_config.toml");
    fs::write(
        &toml_path,
        "[paths]\n\
         kural_db = \"custom/kural.db\"\n\
         [audio]\n\
         master_volume = 0.42\n\
         voice_loop_max_silence_timeouts = 4\n\
         [ai]\n\
         stt_timeout_ms = 12345\n\
         tts_timeout_ms = 23456\n\
         inference_timeout_ms = 6789\n\
         [ui]\n\
         viewport_mode = \"pi7_preview\"\n",
    )
    .expect("write temp config");

    let exe = std::env::current_exe().expect("current_exe");
    let ok_out = std::process::Command::new(&exe)
        .arg("--exact")
        .arg("load_honors_kural_config_env_var")
        .env("KURAL_CONFIG", &toml_path)
        .env("KURAL_CONFIG_TEST_CHILD", "1")
        .env("KURAL_EXPECTED_DB", dir.path().join("custom/kural.db"))
        .output()
        .expect("spawn child test process");
    assert!(
        ok_out.status.success(),
        "KURAL_CONFIG valid child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&ok_out.stdout),
        String::from_utf8_lossy(&ok_out.stderr)
    );

    let missing_path = dir.path().join("does_not_exist.toml");
    let err_out = std::process::Command::new(&exe)
        .arg("--exact")
        .arg("load_honors_kural_config_env_var")
        .env("KURAL_CONFIG", &missing_path)
        .env("KURAL_CONFIG_TEST_CHILD", "1")
        .env("KURAL_CONFIG_EXPECT_MISSING", "1")
        .output()
        .expect("spawn child missing-config test process");
    assert!(
        err_out.status.success(),
        "KURAL_CONFIG missing-file child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&err_out.stdout),
        String::from_utf8_lossy(&err_out.stderr)
    );
}

#[test]
fn validate_rejects_zero_timeouts_and_silence_limit_and_accepts_positive() {
    let mut cfg = AppConfig::default();
    assert!(cfg.validate().is_ok());

    let mut bad_stt = cfg.clone();
    bad_stt.ai.stt_timeout_ms = 0;
    assert!(matches!(
        bad_stt.validate(),
        Err(CoreError::ConfigValidation(_))
    ));

    let mut bad_tts = cfg.clone();
    bad_tts.ai.tts_timeout_ms = 0;
    assert!(matches!(
        bad_tts.validate(),
        Err(CoreError::ConfigValidation(_))
    ));

    let mut bad_inf = cfg.clone();
    bad_inf.ai.inference_timeout_ms = 0;
    assert!(matches!(
        bad_inf.validate(),
        Err(CoreError::ConfigValidation(_))
    ));

    let mut bad_silence = cfg.clone();
    bad_silence.audio.voice_loop_max_silence_timeouts = 0;
    assert!(matches!(
        bad_silence.validate(),
        Err(CoreError::ConfigValidation(_))
    ));

    // Boundary positive values (1) and non-trivial positive values must validate cleanly.
    cfg.ai.stt_timeout_ms = 1;
    cfg.ai.tts_timeout_ms = 1;
    cfg.ai.inference_timeout_ms = 1;
    cfg.audio.voice_loop_max_silence_timeouts = 1;
    assert!(cfg.validate().is_ok());

    cfg.ai.stt_timeout_ms = 8_000;
    cfg.ai.tts_timeout_ms = 15_000;
    cfg.ai.inference_timeout_ms = 5_000;
    cfg.audio.voice_loop_max_silence_timeouts = 3;
    assert!(cfg.validate().is_ok());
}

#[test]
fn telemetry_and_governance_defaults_backward_compat_and_validation() {
    use kural_core::{GovernanceConfig, TelemetryConfig};

    let defaults = AppConfig::default();
    assert_eq!(defaults.telemetry, TelemetryConfig::default());
    assert_eq!(defaults.governance, GovernanceConfig::default());
    assert_eq!(kural_core::CONFIG_SCHEMA_VERSION, "5.0.0");
    assert_eq!(
        defaults.config_schema_version,
        kural_core::CONFIG_SCHEMA_VERSION
    );
    assert!(!defaults.telemetry.trace_enabled);
    assert!(defaults.telemetry.scrub_pii);
    assert_eq!(defaults.telemetry.trace_max_bytes, 5 * 1024 * 1024);
    assert_eq!(defaults.telemetry.trace_max_rotated, 3);
    assert!(defaults.governance.verify_manifest_on_startup);
    assert!(!defaults.governance.strict_manifest);
    assert!(defaults.governance.sentence_governance_enabled);
    assert!(defaults.governance.adult_preserve_verbatim);
    assert!(defaults.governance.kids_max_sentence_words > 0);
    assert!(defaults.governance.kids_max_meaning_chars > 0);
    assert!(
        defaults
            .resolved_trace_path()
            .ends_with("raspi-thiruvalluvar/rag_traces.jsonl")
    );

    let mut bad_bytes = AppConfig::default();
    bad_bytes.telemetry.trace_max_bytes = 0;
    assert!(matches!(
        bad_bytes.validate(),
        Err(CoreError::ConfigValidation(_))
    ));

    let mut bad_words = AppConfig::default();
    bad_words.governance.kids_max_sentence_words = 0;
    assert!(matches!(
        bad_words.validate(),
        Err(CoreError::ConfigValidation(_))
    ));

    let mut bad_chars = AppConfig::default();
    bad_chars.governance.kids_max_meaning_chars = 0;
    assert!(matches!(
        bad_chars.validate(),
        Err(CoreError::ConfigValidation(_))
    ));

    let dir = TempDir::new().expect("tempdir");
    let legacy_path = dir.path().join("legacy.toml");
    fs::write(&legacy_path, "[audio]\nmaster_volume = 0.7\n").expect("write legacy");
    let loaded = AppConfig::load(Some(&legacy_path)).expect("legacy config without new sections");
    assert!(!loaded.telemetry.trace_enabled);
    assert!(loaded.governance.sentence_governance_enabled);

    let custom_trace_path = dir.path().join("custom_trace.toml");
    fs::write(
        &custom_trace_path,
        "[telemetry]\ntrace_file = \"traces/local.jsonl\"\n",
    )
    .expect("write custom trace");
    let loaded_custom = AppConfig::load(Some(&custom_trace_path)).expect("custom trace config");
    assert_eq!(
        loaded_custom.resolved_trace_path(),
        dir.path().join("traces/local.jsonl")
    );
}

#[test]
fn shipped_config_files_match_v400_schema_version_and_validate() {
    for (label, raw) in [
        ("config.toml", include_str!("../../../config.toml")),
        (
            "packaging/linux/config.package.toml",
            include_str!("../../../packaging/linux/config.package.toml"),
        ),
    ] {
        let cfg: AppConfig = toml::from_str(raw).unwrap_or_else(|e| panic!("{label}: {e}"));
        assert_eq!(cfg.config_schema_version, "5.0.0", "{label}");
        assert_eq!(
            cfg.config_schema_version,
            kural_core::CONFIG_SCHEMA_VERSION,
            "{label}"
        );
        assert_eq!(cfg.audio.gpio_button_pin, 26, "{label}");
        cfg.validate().unwrap_or_else(|e| panic!("{label}: {e}"));
    }
}
