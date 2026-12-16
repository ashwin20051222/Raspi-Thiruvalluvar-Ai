//! Optional LangSmith REST run/trace uploader via `reqwest`.

use anyhow::{Context, Result};
use kural_ai::EvalSummary;
use serde::Serialize;
use std::collections::HashMap;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

const DEFAULT_LANGSMITH_ENDPOINT: &str = "https://api.smith.langchain.com";
const DEFAULT_LANGSMITH_PROJECT: &str = "thiruvalluvar-ai-eval";

/// Environment configuration for optional LangSmith Cloud / self-hosted REST trace synchronization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LangSmithConfig {
    pub enabled: bool,
    pub endpoint: String,
    pub api_key: String,
    pub project: String,
}

impl LangSmithConfig {
    /// Load LangSmith settings from process env (first populating unset keys from `eval_lab/.env` if present).
    pub fn from_env(dotenv_path: Option<&Path>) -> Self {
        let mut file_env = HashMap::new();
        if let Some(p) = dotenv_path
            && p.is_file()
            && let Ok(raw) = std::fs::read_to_string(p)
        {
            for line in raw.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                if let Some((k, v)) = trimmed.split_once('=') {
                    file_env.insert(k.trim().to_string(), v.trim().to_string());
                }
            }
        }

        let get_var = |key: &str| -> Option<String> {
            std::env::var(key)
                .ok()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| file_env.get(key).filter(|s| !s.trim().is_empty()).cloned())
        };

        let tracing = get_var("LANGCHAIN_TRACING_V2")
            .unwrap_or_default()
            .eq_ignore_ascii_case("true");
        let api_key = get_var("LANGSMITH_API_KEY").unwrap_or_default();
        let endpoint = get_var("LANGSMITH_ENDPOINT")
            .unwrap_or_else(|| DEFAULT_LANGSMITH_ENDPOINT.to_string())
            .trim_end_matches('/')
            .to_string();
        let project = get_var("LANGSMITH_PROJECT")
            .or_else(|| get_var("LANGCHAIN_PROJECT"))
            .unwrap_or_else(|| DEFAULT_LANGSMITH_PROJECT.to_string());

        let placeholder_key = api_key == "lsv2_pt_replace_me";
        Self {
            enabled: tracing && !api_key.is_empty() && !placeholder_key,
            endpoint,
            api_key,
            project,
        }
    }
}

/// Payload posted to LangSmith `POST /runs`.
#[derive(Debug, Clone, Serialize)]
pub struct LangSmithRunPayload {
    pub id: String,
    pub name: String,
    pub run_type: String,
    pub session_name: String,
    pub start_time: String,
    pub end_time: String,
    pub inputs: LangSmithParitySummaryPayload,
    pub outputs: LangSmithParitySummaryPayload,
}

#[derive(Debug, Clone, Serialize)]
pub struct LangSmithParitySummaryPayload {
    pub dataset: String,
    pub embeddings_loaded: bool,
    pub total_cases: usize,
    pub recall_at_1: f64,
    pub recall_at_3: f64,
    pub recall_at_15: f64,
    pub mrr_at_10: f64,
    pub citation_grounding_rate: f64,
    pub oos_f1: f64,
    pub age_tier_accuracy: f64,
    pub exact_p50_ms: f64,
    pub semantic_p95_ms: f64,
}

impl LangSmithParitySummaryPayload {
    pub fn from_summary(summary: &EvalSummary, dataset_name: &str) -> Self {
        Self {
            dataset: dataset_name.to_string(),
            embeddings_loaded: summary.embeddings_loaded,
            total_cases: summary.total_cases,
            recall_at_1: summary.recall_at_1,
            recall_at_3: summary.recall_at_3,
            recall_at_15: summary.recall_at_15,
            mrr_at_10: summary.mrr_at_10,
            citation_grounding_rate: summary.citation_grounding_rate,
            oos_f1: summary.oos_f1,
            age_tier_accuracy: summary.age_tier_accuracy,
            exact_p50_ms: summary.exact_p50_ms,
            semantic_p95_ms: summary.semantic_p95_ms,
        }
    }
}

/// Build the LangSmith `/runs` REST payload from an [`EvalSummary`].
pub fn build_langsmith_run_payload(
    summary: &EvalSummary,
    dataset_name: &str,
    project: &str,
) -> LangSmithRunPayload {
    let now_iso = kural_ai::current_utc_rfc3339();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    // Deterministic UUIDv4-formatted run identifier from monotonic timestamp + process id
    let hi: u64 = (nanos as u64) ^ 0x5468_6972_7576_616c;
    let lo: u64 = ((nanos >> 64) as u64) ^ (u64::from(std::process::id()) << 16) ^ 0x004b_7572_616c;
    let id = format!(
        "{:08x}-{:04x}-4{:03x}-8{:03x}-{:012x}",
        (hi >> 32) as u32,
        ((hi >> 16) & 0xffff) as u16,
        (hi & 0x0fff) as u16,
        ((lo >> 48) & 0x0fff) as u16,
        lo & 0xffff_ffff_ffff
    );

    let metrics = LangSmithParitySummaryPayload::from_summary(summary, dataset_name);
    LangSmithRunPayload {
        id,
        name: "thiruvalluvar_rust_eval_parity".to_string(),
        run_type: "chain".to_string(),
        session_name: project.to_string(),
        start_time: now_iso.clone(),
        end_time: now_iso,
        inputs: metrics.clone(),
        outputs: metrics,
    }
}

/// Upload parity summary metrics to LangSmith (`POST <endpoint>/runs`) if `cfg.enabled` is true.
/// Returns `Ok(false)` cleanly when tracing is disabled or API key is unset/placeholder.
pub fn log_to_langsmith_if_enabled(
    cfg: &LangSmithConfig,
    summary: &EvalSummary,
    dataset_name: &str,
) -> Result<bool> {
    if !cfg.enabled {
        return Ok(false);
    }
    let payload = build_langsmith_run_payload(summary, dataset_name, &cfg.project);
    let url = format!("{}/runs", cfg.endpoint.trim_end_matches('/'));
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("creating tokio runtime for LangSmith upload")?;

    rt.block_on(async move {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(10))
            .build()
            .context("building reqwest client")?;
        let resp = client
            .post(&url)
            .header("x-api-key", &cfg.api_key)
            .json(&payload)
            .send()
            .await
            .with_context(|| format!("posting LangSmith run to {url}"))?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("LangSmith upload failed with HTTP {status}: {body}");
        }
        Ok(true)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use tempfile::TempDir;

    fn sample_summary() -> EvalSummary {
        EvalSummary {
            schema_version: 1,
            embeddings_loaded: true,
            total_cases: 1,
            retrieval_cases: 1,
            recall_at_1: 1.0,
            recall_at_3: 1.0,
            recall_at_15: 1.0,
            mrr_at_10: 1.0,
            citation_grounding_rate: 1.0,
            oos_precision: 1.0,
            oos_recall: 1.0,
            oos_f1: 1.0,
            age_tier_accuracy: 1.0,
            exact_p50_ms: 0.2,
            semantic_p50_ms: 2.0,
            semantic_p95_ms: 4.0,
            semantic_p99_ms: 5.0,
            by_slice: BTreeMap::new(),
            cases: Vec::new(),
        }
    }

    #[test]
    fn disabled_or_placeholder_langsmith_config_noops_cleanly() {
        let tmp = TempDir::new().expect("tempdir");
        let env_file = tmp.path().join(".env");
        std::fs::write(
            &env_file,
            "LANGCHAIN_TRACING_V2=true\nLANGCHAIN_PROJECT=thiruvalluvar-ai-eval\nLANGSMITH_API_KEY=lsv2_pt_replace_me\n",
        )
        .unwrap();

        let cfg = LangSmithConfig::from_env(Some(&env_file));
        if std::env::var("LANGSMITH_API_KEY")
            .ok()
            .filter(|s| !s.is_empty() && s != "lsv2_pt_replace_me")
            .is_none()
        {
            assert!(!cfg.enabled);
            let logged = log_to_langsmith_if_enabled(&cfg, &sample_summary(), "stub.jsonl")
                .expect("disabled upload should noop cleanly");
            assert!(!logged);
        }
    }

    #[test]
    fn payload_builder_emits_expected_langsmith_schema() {
        let payload = build_langsmith_run_payload(
            &sample_summary(),
            "golden_eval_v1.jsonl",
            "thiruvalluvar-ai-eval",
        );
        assert_eq!(payload.name, "thiruvalluvar_rust_eval_parity");
        assert_eq!(payload.run_type, "chain");
        assert_eq!(payload.session_name, "thiruvalluvar-ai-eval");
        assert_eq!(payload.outputs.dataset, "golden_eval_v1.jsonl");
        assert_eq!(payload.id.len(), 36);
    }
}
