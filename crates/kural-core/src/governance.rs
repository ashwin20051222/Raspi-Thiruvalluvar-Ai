use crate::{
    AgeGroup, CanonicalDataset, CoreError, EnrichedKuralRecord, GovernanceConfig, Scholar, is_nfc,
    normalize_nfc_trimmed,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

/// Governance schema version recorded in `models/manifest.json` and SQLite `db_meta`.
pub const GOVERNANCE_SCHEMA_VERSION: u32 = 1;

/// Canonical scholar & open-weight attribution notice recorded in SQLite `db_meta`.
pub const SCHOLAR_ATTRIBUTION_NOTICE: &str = "Classical Tamil & English Thirukkural commentaries (Mu. Va., Solomon Pappiah, Kalaignar M. Karunanidhi, Parimelazhagar) and offline Sherpa-ONNX / Model2Vec open weights; inspect models/manifest.json for full provenance.";

/// Explicit license/source attribution entry recorded in [`ArtifactManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScholarAttribution {
    pub id: String,
    pub display_name: String,
    pub license_or_source: String,
}

/// Cryptographic digest record for a corpus or offline model artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactDigest {
    /// Semantic role such as `"embeddings"`, `"stt_ta"`, `"stt_en"`, `"tts_ta"`, `"tts_en"`, `"vad"`, `"reranker"`, or `"kural_db"`.
    pub role: String,
    /// Relative path beneath `models_dir` (or database file path when `role == "kural_db"`).
    pub relative_path: String,
    /// Expected lowercase 64-char SHA-256 hex digest.
    pub sha256: String,
    /// When `false`, absence on disk is tolerated cleanly (e.g. optional stage-2 reranker).
    #[serde(default = "default_required_true")]
    pub required: bool,
}

const fn default_required_true() -> bool {
    true
}

/// Cryptographic & scholarly provenance manifest (`models/manifest.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactManifest {
    pub schema_version: u32,
    pub generated_at: String,
    pub corpus_version: String,
    pub attributions: Vec<ScholarAttribution>,
    pub artifacts: Vec<ArtifactDigest>,
}

/// Outcome returned by [`verify_artifact_manifest`] or [`verify_sha256sums_file`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestReport {
    pub verified: bool,
    pub checked_count: usize,
    pub missing_required: Vec<String>,
    pub mismatched: Vec<String>,
    pub missing_optional: Vec<String>,
    pub rejected_paths: Vec<String>,
    pub invalid_attributions: bool,
}

/// Return canonical default scholar and model provenance records.
pub fn canonical_default_attributions() -> Vec<ScholarAttribution> {
    vec![
        ScholarAttribution {
            id: "thirukkural_canonical".into(),
            display_name: "Thirukkural 1,330 Couplets (Classical Tamil)".into(),
            license_or_source: "Public Domain Classical Tamil Text + Project Curated Corpus".into(),
        },
        ScholarAttribution {
            id: "scholar_mu_va".into(),
            display_name: "Dr. Mu. Varadarajan (மு.வ.) Tamil Commentary".into(),
            license_or_source: "Educational / Non-Commercial Classical Commentary Attribution"
                .into(),
        },
        ScholarAttribution {
            id: "scholar_solomon".into(),
            display_name: "Solomon Pappiah (சாலமன் பாப்பையா) Tamil Commentary".into(),
            license_or_source: "Attributed Classical Commentary Reference".into(),
        },
        ScholarAttribution {
            id: "scholar_kalaignar".into(),
            display_name: "M. Karunanidhi (கலைஞர்) Kuraloviyam / Commentary".into(),
            license_or_source: "Attributed Classical Commentary Reference".into(),
        },
        ScholarAttribution {
            id: "scholar_parimel".into(),
            display_name: "Parimelazhagar (பரிமேலழகர்) Classical Commentary".into(),
            license_or_source: "Public Domain Classical Commentary (13th Century CE)".into(),
        },
        ScholarAttribution {
            id: "offline_weights".into(),
            display_name: "Model2Vec / Sherpa-ONNX / Piper / Silero VAD Offline Weights".into(),
            license_or_source: "MIT / Apache-2.0 Upstream Model Licenses".into(),
        },
    ]
}

/// Compute lowercase hexadecimal SHA-256 over arbitrary bytes in pure Rust (`#[forbid(unsafe_code)]`).
pub fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    encode_lower_hex(&hasher.finalize())
}

/// Stream a file through a 64 KiB buffer and return its lowercase SHA-256 hex digest.
pub fn sha256_file_hex(path: &Path) -> Result<String, CoreError> {
    read_streaming_sha256(path)
}

/// Compute a deterministic SHA-256 fingerprint across the canonical 1,330 Kurals (`1..=1330`).
pub fn compute_canonical_corpus_sha256(canonical: &CanonicalDataset) -> String {
    let mut sorted: Vec<&_> = canonical.kurals.iter().collect();
    sorted.sort_by_key(|k| k.number);
    let mut hasher = Sha256::new();
    for k in sorted {
        hasher.update(k.number.to_le_bytes());
        hasher.update(b"|");
        hasher.update(k.line1_ta.as_bytes());
        hasher.update(b"|");
        hasher.update(k.line2_ta.as_bytes());
        hasher.update(b"|");
        hasher.update(k.translation_en.as_bytes());
        hasher.update(b"\n");
    }
    encode_lower_hex(&hasher.finalize())
}

/// Verify an [`ArtifactManifest`] against files in `models_dir` and optional `db_path`.
pub fn verify_artifact_manifest(
    models_dir: &Path,
    db_path: Option<&Path>,
    manifest: &ArtifactManifest,
) -> ManifestReport {
    let invalid_attributions = manifest.attributions.is_empty()
        || manifest.attributions.iter().any(|a| {
            a.id.trim().is_empty()
                || a.display_name.trim().is_empty()
                || a.license_or_source.trim().is_empty()
        });

    let mut checked_count = 0usize;
    let mut missing_required = Vec::new();
    let mut mismatched = Vec::new();
    let mut missing_optional = Vec::new();
    let mut rejected_paths = Vec::new();

    for entry in &manifest.artifacts {
        let Some(safe_rel) = is_safe_relative_path(&entry.relative_path) else {
            rejected_paths.push(entry.relative_path.clone());
            continue;
        };

        let resolved_path = if entry.role == "kural_db" {
            match db_path {
                Some(p) => p.to_path_buf(),
                None => models_dir.join(&safe_rel),
            }
        } else {
            models_dir.join(&safe_rel)
        };

        let is_optional_reranker = entry.role == "reranker" || safe_rel.starts_with("reranker");
        let is_required = entry.required && !is_optional_reranker;
        if !resolved_path.is_file() {
            if is_required {
                missing_required.push(entry.relative_path.clone());
            } else {
                missing_optional.push(entry.relative_path.clone());
            }
            continue;
        }

        let expected = entry.sha256.trim().to_ascii_lowercase();
        if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
            mismatched.push(entry.relative_path.clone());
            continue;
        }

        match read_streaming_sha256(&resolved_path) {
            Ok(actual) => {
                checked_count += 1;
                if actual != expected {
                    mismatched.push(entry.relative_path.clone());
                }
            }
            Err(_) => {
                mismatched.push(entry.relative_path.clone());
            }
        }
    }

    let verified = !invalid_attributions
        && missing_required.is_empty()
        && mismatched.is_empty()
        && rejected_paths.is_empty();

    ManifestReport {
        verified,
        checked_count,
        missing_required,
        mismatched,
        missing_optional,
        rejected_paths,
        invalid_attributions,
    }
}

/// Explicit provenance tag tying any rendered/spoken sentence back to canonical corpus or KB.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SentenceProvenance {
    pub kural_number: Option<u16>,
    pub kb_id: Option<i64>,
    pub scholar: Option<Scholar>,
}

/// Output channel for sentence-level governance checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GovernanceTarget {
    Display,
    Tts,
}

/// Outcome returned by [`SentenceGovernor`] after provenance, cleanliness, and age-tier verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SentenceGovernanceReport {
    pub text: String,
    pub passed: bool,
    pub violations: Vec<String>,
    pub adjustments: Vec<String>,
}

/// Pure-Rust sentence governance policy checker (`seed_db` / `kural-enricher` and pre-UI/pre-TTS).
#[derive(Debug, Clone)]
pub struct SentenceGovernor {
    config: GovernanceConfig,
}

impl SentenceGovernor {
    /// Construct a new pure-Rust [`SentenceGovernor`] from [`GovernanceConfig`].
    pub fn new(config: GovernanceConfig) -> Self {
        Self { config }
    }

    /// Validate provenance, Unicode NFC, TTS symbol cleanliness, and age-tier readability/verbatim policy.
    pub fn govern_text(
        &self,
        raw: &str,
        age: AgeGroup,
        target: GovernanceTarget,
        provenance: Option<&SentenceProvenance>,
        require_provenance: bool,
    ) -> SentenceGovernanceReport {
        let mut violations = Vec::new();
        let mut adjustments = Vec::new();

        if require_provenance {
            let valid_prov = provenance.is_some_and(|p| {
                p.kural_number.is_some_and(|n| (1..=1330).contains(&n))
                    || p.kb_id.is_some_and(|id| id > 0)
            });
            if !valid_prov {
                violations.push("missing_verified_provenance".to_string());
            }
        }

        let lower = raw.to_ascii_lowercase();
        if lower.contains("<script") || lower.contains("</script") || lower.contains("<iframe") {
            violations.push("unsafe_markup_detected".to_string());
        }

        if !self.config.sentence_governance_enabled {
            return SentenceGovernanceReport {
                text: raw.to_string(),
                passed: violations.is_empty(),
                violations,
                adjustments,
            };
        }

        if age == AgeGroup::Adult
            && target == GovernanceTarget::Display
            && self.config.adult_preserve_verbatim
        {
            if !is_nfc(raw) {
                adjustments.push("non_nfc_classical_input_detected".to_string());
            }
            return SentenceGovernanceReport {
                text: raw.to_string(),
                passed: violations.is_empty(),
                violations,
                adjustments,
            };
        }

        let mut cleaned = String::with_capacity(raw.len());
        let mut stripped_any = false;
        let strip_emojis = target == GovernanceTarget::Tts;
        for ch in raw.chars() {
            let is_disallowed_ctrl = ch.is_control() && ch != '\n' && ch != '\r' && ch != '\t';
            if is_disallowed_ctrl || (strip_emojis && is_unsupported_tts_symbol(ch)) {
                stripped_any = true;
                continue;
            }
            cleaned.push(ch);
        }
        if stripped_any {
            adjustments.push("stripped_unsupported_chars".to_string());
        }

        let collapsed = normalize_whitespace_preserving_newlines(&cleaned);
        let nfc_changed = !is_nfc(&collapsed);
        let mut current = normalize_nfc_trimmed(&collapsed);
        if nfc_changed {
            adjustments.push("normalized_unicode_nfc".to_string());
        }

        if age == AgeGroup::Kids && target == GovernanceTarget::Tts {
            let max_words = self.config.kids_max_sentence_words.max(1);
            let paced = pace_long_sentences(&current, max_words);
            if paced != current {
                current = paced;
                adjustments.push("kids_sentence_paced".to_string());
            }
        }

        SentenceGovernanceReport {
            text: current,
            passed: violations.is_empty(),
            violations,
            adjustments,
        }
    }

    /// Audit an enriched Kural record (`kural_child`, `kural_youth`, `kural_adult`) during corpus build.
    pub fn audit_enriched_record(&self, rec: &EnrichedKuralRecord) -> SentenceGovernanceReport {
        let mut violations = Vec::new();
        let mut adjustments = Vec::new();

        if !(1..=1330).contains(&rec.kural_number) {
            violations.push(format!("kural #{} out of 1..=1330", rec.kural_number));
        }

        let fields: [(&str, AgeGroup, &str); 8] = [
            (
                "child.simple_meaning_ta",
                AgeGroup::Kids,
                &rec.child.simple_meaning_ta,
            ),
            (
                "child.simple_meaning_en",
                AgeGroup::Kids,
                &rec.child.simple_meaning_en,
            ),
            (
                "child.kutty_story_ta",
                AgeGroup::Kids,
                &rec.child.kutty_story_ta,
            ),
            (
                "child.kutty_story_en",
                AgeGroup::Kids,
                &rec.child.kutty_story_en,
            ),
            ("youth.analysis_ta", AgeGroup::Youth, &rec.youth.analysis_ta),
            ("youth.analysis_en", AgeGroup::Youth, &rec.youth.analysis_en),
            (
                "adult.reflection_ta",
                AgeGroup::Adult,
                &rec.adult.reflection_ta,
            ),
            (
                "adult.reflection_en",
                AgeGroup::Adult,
                &rec.adult.reflection_en,
            ),
        ];

        for (label, _age, text) in fields {
            if !is_nfc(text) {
                violations.push(format!(
                    "kural #{}: {label} is not Unicode NFC",
                    rec.kural_number
                ));
            }
            if text.chars().any(|c| c.is_control() && c != '\n') {
                violations.push(format!(
                    "kural #{}: {label} contains disallowed control characters",
                    rec.kural_number
                ));
            }
            let lower = text.to_ascii_lowercase();
            if lower.contains("<script") || lower.contains("</script") || lower.contains("<iframe")
            {
                violations.push(format!(
                    "kural #{}: {label} contains disallowed HTML markup",
                    rec.kural_number
                ));
            }
        }

        if rec.child.simple_meaning_en.chars().count() > self.config.kids_max_meaning_chars
            || rec.child.simple_meaning_ta.chars().count() > self.config.kids_max_meaning_chars
        {
            adjustments.push(format!(
                "kural #{}: kids_meaning_chars_soft_limit",
                rec.kural_number
            ));
        }

        SentenceGovernanceReport {
            text: String::new(),
            passed: violations.is_empty(),
            violations,
            adjustments,
        }
    }
}

fn is_unsupported_tts_symbol(ch: char) -> bool {
    let code = ch as u32;
    matches!(
        code,
        0x1F000..=0x1FAFF | 0x2600..=0x27BF | 0xFE0E..=0xFE0F | 0x200D
    )
}

fn normalize_whitespace_preserving_newlines(input: &str) -> String {
    let mut lines_out = Vec::new();
    for line in input.lines() {
        let collapsed: String = line.split_whitespace().collect::<Vec<_>>().join(" ");
        lines_out.push(collapsed);
    }
    lines_out.join("\n")
}

fn pace_long_sentences(input: &str, max_words: usize) -> String {
    let mut lines_out = Vec::new();
    for line in input.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.len() <= max_words {
            lines_out.push(line.to_string());
            continue;
        }
        let mut paced = String::new();
        for (idx, chunk) in words.chunks(max_words).enumerate() {
            if idx > 0 {
                if !paced.ends_with(['.', '!', '?', ';']) {
                    paced.push('.');
                }
                paced.push(' ');
            }
            paced.push_str(&chunk.join(" "));
        }
        lines_out.push(paced);
    }
    lines_out.join("\n")
}

/// Parse and verify a standard `SHA256SUMS` file (`<hex>  <rel_path>`) inside `base_dir`.
pub fn verify_sha256sums_file(
    base_dir: &Path,
    sums_path: &Path,
) -> Result<ManifestReport, CoreError> {
    let raw = std::fs::read_to_string(sums_path).map_err(|source| CoreError::Io {
        path: sums_path.to_path_buf(),
        source,
    })?;

    let mut checked_count = 0usize;
    let mut missing_required = Vec::new();
    let mut mismatched = Vec::new();
    let mut rejected_paths = Vec::new();

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((digest_raw, rel_raw)) = trimmed.split_once(char::is_whitespace) else {
            mismatched.push(trimmed.to_string());
            continue;
        };
        let expected = digest_raw.trim().to_ascii_lowercase();
        let rel_trimmed = rel_raw.trim().trim_start_matches('*').trim();
        let Some(safe_rel) = is_safe_relative_path(rel_trimmed) else {
            rejected_paths.push(rel_trimmed.to_string());
            continue;
        };
        if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
            mismatched.push(rel_trimmed.to_string());
            continue;
        }
        let target = base_dir.join(&safe_rel);
        if !target.is_file() {
            missing_required.push(rel_trimmed.to_string());
            continue;
        }
        match read_streaming_sha256(&target) {
            Ok(actual) => {
                checked_count += 1;
                if actual != expected {
                    mismatched.push(rel_trimmed.to_string());
                }
            }
            Err(_) => mismatched.push(rel_trimmed.to_string()),
        }
    }

    let verified =
        missing_required.is_empty() && mismatched.is_empty() && rejected_paths.is_empty();
    Ok(ManifestReport {
        verified,
        checked_count,
        missing_required,
        mismatched,
        missing_optional: Vec::new(),
        rejected_paths,
        invalid_attributions: false,
    })
}

/// Check whether `models_dir` has a `manifest.json` or `SHA256SUMS` and verify it on startup.
pub fn verify_models_startup(
    models_dir: &Path,
    db_path: Option<&Path>,
) -> Result<Option<ManifestReport>, CoreError> {
    let manifest_path = models_dir.join("manifest.json");
    if manifest_path.is_file() {
        let raw = std::fs::read_to_string(&manifest_path).map_err(|source| CoreError::Io {
            path: manifest_path.clone(),
            source,
        })?;
        let manifest: ArtifactManifest =
            serde_json::from_str(&raw).map_err(|source| CoreError::Json {
                path: manifest_path,
                source,
            })?;
        return Ok(Some(verify_artifact_manifest(
            models_dir, db_path, &manifest,
        )));
    }

    let sums_path = models_dir.join("SHA256SUMS");
    if sums_path.is_file() {
        return Ok(Some(verify_sha256sums_file(models_dir, &sums_path)?));
    }

    Ok(None)
}

/// Build an [`ArtifactManifest`] by hashing populated artifacts under `models_dir` and `db_path`.
pub fn build_artifact_manifest(
    models_dir: &Path,
    db_path: Option<&Path>,
    generated_at: String,
    corpus_version: String,
) -> Result<ArtifactManifest, CoreError> {
    let mut artifacts = Vec::new();
    if models_dir.is_dir() {
        let mut stack = vec![models_dir.to_path_buf()];
        let mut discovered = Vec::new();
        while let Some(dir) = stack.pop() {
            let entries = std::fs::read_dir(&dir).map_err(|source| CoreError::Io {
                path: dir.clone(),
                source,
            })?;
            for entry in entries {
                let entry = entry.map_err(|source| CoreError::Io {
                    path: dir.clone(),
                    source,
                })?;
                let file_type = entry.file_type().map_err(|source| CoreError::Io {
                    path: entry.path(),
                    source,
                })?;
                let p = entry.path();
                if file_type.is_dir() {
                    stack.push(p);
                } else if file_type.is_file() {
                    let name = entry.file_name();
                    if name == "manifest.json" || name == "SHA256SUMS" {
                        continue;
                    }
                    if let Ok(rel) = p.strip_prefix(models_dir) {
                        discovered.push((rel.to_string_lossy().replace('\\', "/"), p));
                    }
                }
            }
        }
        discovered.sort_by(|a, b| a.0.cmp(&b.0));
        for (rel, full_path) in discovered {
            let role = if rel.starts_with("embeddings/") {
                "embeddings"
            } else if rel.starts_with("vad/") {
                "vad"
            } else if rel.starts_with("stt_en/") {
                "stt_en"
            } else if rel.starts_with("stt_ta/") {
                "stt_ta"
            } else if rel.starts_with("tts/ta/") {
                "tts_ta"
            } else if rel.starts_with("tts/en/") {
                "tts_en"
            } else if rel.starts_with("reranker/") || rel == "reranker_int8.onnx" {
                "reranker"
            } else {
                "model_asset"
            };
            let sha256 = sha256_file_hex(&full_path)?;
            artifacts.push(ArtifactDigest {
                role: role.to_string(),
                required: role != "reranker",
                relative_path: rel,
                sha256,
            });
        }
    }

    if let Some(db) = db_path
        && db.is_file()
    {
        let db_name = db
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("thirukkural.db");
        artifacts.push(ArtifactDigest {
            role: "kural_db".to_string(),
            relative_path: db_name.to_string(),
            sha256: sha256_file_hex(db)?,
            required: true,
        });
    }

    Ok(ArtifactManifest {
        schema_version: GOVERNANCE_SCHEMA_VERSION,
        generated_at,
        corpus_version,
        attributions: canonical_default_attributions(),
        artifacts,
    })
}

fn encode_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from(HEX[usize::from(b >> 4)]));
        out.push(char::from(HEX[usize::from(b & 0x0F)]));
    }
    out
}

#[allow(dead_code)]
fn is_safe_relative_path(rel: &str) -> Option<PathBuf> {
    let trimmed = rel.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path = Path::new(trimmed);
    if path.is_absolute() {
        return None;
    }
    for comp in path.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(path.to_path_buf())
}

#[allow(dead_code)]
fn read_streaming_sha256(path: &Path) -> Result<String, CoreError> {
    let mut file = File::open(path).map_err(|source| CoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|source| CoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(encode_lower_hex(&hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn manifest_verification_checks_sha256_optional_and_traversal_guards() {
        let dir = TempDir::new().expect("tempdir");
        let models_dir = dir.path().join("models");
        fs::create_dir_all(models_dir.join("embeddings")).unwrap();
        let safetensors = models_dir.join("embeddings/model.safetensors");
        fs::write(&safetensors, b"weights-v1").unwrap();
        let db_path = dir.path().join("thirukkural.db");
        fs::write(&db_path, b"sqlite-corpus-bytes").unwrap();

        let h_weights = sha256_file_hex(&safetensors).expect("hash weights");
        let h_db = sha256_file_hex(&db_path).expect("hash db");
        assert_eq!(h_weights.len(), 64);

        let manifest = ArtifactManifest {
            schema_version: GOVERNANCE_SCHEMA_VERSION,
            generated_at: "2026-12-15T00:00:00Z".into(),
            corpus_version: "1330-v1".into(),
            attributions: canonical_default_attributions(),
            artifacts: vec![
                ArtifactDigest {
                    role: "embeddings".into(),
                    relative_path: "embeddings/model.safetensors".into(),
                    sha256: h_weights.clone(),
                    required: true,
                },
                ArtifactDigest {
                    role: "kural_db".into(),
                    relative_path: "thirukkural.db".into(),
                    sha256: h_db,
                    required: true,
                },
                ArtifactDigest {
                    role: "reranker".into(),
                    relative_path: "reranker/reranker.int8.onnx".into(),
                    sha256: "0".repeat(64),
                    required: false,
                },
            ],
        };

        let ok = verify_artifact_manifest(&models_dir, Some(&db_path), &manifest);
        assert!(ok.verified, "valid manifest failed: {ok:?}");
        assert_eq!(ok.checked_count, 2);
        assert_eq!(ok.missing_optional, vec!["reranker/reranker.int8.onnx"]);

        // Tamper weights -> mismatch caught
        fs::write(&safetensors, b"tampered-weights").unwrap();
        let bad = verify_artifact_manifest(&models_dir, Some(&db_path), &manifest);
        assert!(!bad.verified);
        assert_eq!(bad.mismatched, vec!["embeddings/model.safetensors"]);

        // Traversal path rejected cleanly
        let mut bad_path_manifest = manifest.clone();
        bad_path_manifest.artifacts.push(ArtifactDigest {
            role: "evil".into(),
            relative_path: "../outside.bin".into(),
            sha256: h_weights,
            required: true,
        });
        let trav = verify_artifact_manifest(&models_dir, Some(&db_path), &bad_path_manifest);
        assert!(!trav.verified);
        assert_eq!(trav.rejected_paths, vec!["../outside.bin"]);

        // Empty attributions fail governance check
        let mut no_attr = manifest;
        no_attr.attributions.clear();
        let no_attr_res = verify_artifact_manifest(&models_dir, Some(&db_path), &no_attr);
        assert!(!no_attr_res.verified);
        assert!(no_attr_res.invalid_attributions);
    }

    #[test]
    fn verify_sha256sums_handles_valid_and_mismatched_lines() {
        let dir = TempDir::new().expect("tempdir");
        fs::create_dir_all(dir.path().join("vad")).unwrap();
        let vad = dir.path().join("vad/silero_vad.onnx");
        fs::write(&vad, b"vad-bytes").unwrap();
        let digest = sha256_file_hex(&vad).unwrap();
        let sums = dir.path().join("SHA256SUMS");
        fs::write(&sums, format!("{digest}  ./vad/silero_vad.onnx\n")).unwrap();

        let ok = verify_sha256sums_file(dir.path(), &sums).expect("verify sums");
        assert!(ok.verified);
        assert_eq!(ok.checked_count, 1);

        fs::write(&vad, b"vad-corrupt").unwrap();
        let bad = verify_sha256sums_file(dir.path(), &sums).expect("verify sums corrupt");
        assert!(!bad.verified);
        assert_eq!(bad.mismatched, vec!["./vad/silero_vad.onnx"]);
    }

    #[test]
    fn sentence_governor_enforces_provenance_tts_hygiene_kids_pacing_and_adult_verbatim() {
        let gov = SentenceGovernor::new(GovernanceConfig::default());

        // 1. Missing provenance rejected when required.
        let ungrounded = gov.govern_text(
            "Virtue matters in life.",
            AgeGroup::Youth,
            GovernanceTarget::Display,
            None,
            true,
        );
        assert!(!ungrounded.passed);
        assert!(
            ungrounded
                .violations
                .iter()
                .any(|v| v.contains("provenance"))
        );

        // 2. TTS strips emojis & control characters while preserving Tamil + punctuation.
        let prov = SentenceProvenance {
            kural_number: Some(1),
            kb_id: None,
            scholar: Some(Scholar::MuVa),
        };
        let tts = gov.govern_text(
            "அகர\u{0007} முதல\nபகவன் 🎙️✨ உலகு.",
            AgeGroup::Kids,
            GovernanceTarget::Tts,
            Some(&prov),
            true,
        );
        assert!(tts.passed);
        assert!(!tts.text.contains('🎙'));
        assert!(!tts.text.contains('\u{0007}'));
        assert!(tts.text.contains("அகர முதல"));
        assert!(
            tts.adjustments
                .iter()
                .any(|a| a.contains("stripped_unsupported_chars"))
        );

        // 3. Kids overly long sentence gets paced cleanly for TTS and logged.
        let long_kids = "Kindness helps everyone learn together in school every single morning when friends share books and listen patiently without shouting across the classroom hall today.";
        let paced = gov.govern_text(
            long_kids,
            AgeGroup::Kids,
            GovernanceTarget::Tts,
            Some(&prov),
            true,
        );
        assert!(paced.passed);
        assert!(
            paced
                .adjustments
                .iter()
                .any(|a| a.contains("kids_sentence_paced"))
        );

        // 4. Adult display preserves classical scholar prose verbatim without truncating.
        let adult_text = "எல்லா எழுத்துக்களும் அகரத்தை முதலாக உடையன; அதுபோல உலகம் இறைவனை முதலாக உடையது என்பது மு.வ. உரையின் தெளிவான முழு விளக்கமாகும்.".repeat(3);
        let adult = gov.govern_text(
            &adult_text,
            AgeGroup::Adult,
            GovernanceTarget::Display,
            Some(&prov),
            true,
        );
        assert!(adult.passed);
        assert_eq!(adult.text, adult_text);
        assert!(adult.adjustments.is_empty());
    }

    #[test]
    fn build_and_verify_manifest_handles_optional_reranker_int8_onnx() {
        let dir = TempDir::new().expect("tempdir");
        let models_dir = dir.path().join("models");
        fs::create_dir_all(models_dir.join("embeddings")).unwrap();
        fs::create_dir_all(models_dir.join("reranker")).unwrap();
        fs::write(models_dir.join("embeddings/model.safetensors"), b"emb").unwrap();
        let reranker_path = models_dir.join("reranker/reranker_int8.onnx");
        fs::write(&reranker_path, b"int8-reranker-onnx").unwrap();
        let db_path = dir.path().join("thirukkural.db");
        fs::write(&db_path, b"db").unwrap();

        let manifest = build_artifact_manifest(
            &models_dir,
            Some(&db_path),
            "2026-12-16T00:00:00Z".into(),
            "1330-v1".into(),
        )
        .expect("build manifest");

        let reranker_entry = manifest
            .artifacts
            .iter()
            .find(|a| a.relative_path == "reranker/reranker_int8.onnx")
            .expect("reranker entry present in built manifest");
        assert_eq!(reranker_entry.role, "reranker");
        assert!(!reranker_entry.required);

        // 1. Present and valid -> verified with no missing optional files.
        let report_present = verify_artifact_manifest(&models_dir, Some(&db_path), &manifest);
        assert!(report_present.verified);
        assert_eq!(report_present.checked_count, 3);
        assert!(report_present.missing_optional.is_empty());

        // 2. Tampered -> fails verification.
        fs::write(&reranker_path, b"tampered-reranker").unwrap();
        let report_tampered = verify_artifact_manifest(&models_dir, Some(&db_path), &manifest);
        assert!(!report_tampered.verified);
        assert_eq!(
            report_tampered.mismatched,
            vec!["reranker/reranker_int8.onnx"]
        );

        // 3. Removed -> tolerated cleanly as optional (verified = true, recorded in missing_optional).
        fs::remove_file(&reranker_path).unwrap();
        let report_missing = verify_artifact_manifest(&models_dir, Some(&db_path), &manifest);
        assert!(report_missing.verified);
        assert_eq!(
            report_missing.missing_optional,
            vec!["reranker/reranker_int8.onnx"]
        );

        // 4. Legacy/hand-crafted JSON omitting `required` on role="reranker" still stays optional.
        let json_no_req = format!(
            r#"{{"role":"reranker","relative_path":"reranker/reranker_int8.onnx","sha256":"{}"}}"#,
            "a".repeat(64)
        );
        let parsed_digest: ArtifactDigest =
            serde_json::from_str(&json_no_req).expect("parse digest");
        let mut custom_manifest = manifest;
        custom_manifest
            .artifacts
            .retain(|a| a.relative_path != "reranker/reranker_int8.onnx");
        custom_manifest.artifacts.push(parsed_digest);
        let report_custom = verify_artifact_manifest(&models_dir, Some(&db_path), &custom_manifest);
        assert!(report_custom.verified);
        assert_eq!(
            report_custom.missing_optional,
            vec!["reranker/reranker_int8.onnx"]
        );
    }
}
