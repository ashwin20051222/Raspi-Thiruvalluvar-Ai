use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::time::Instant;

use kural_core::{AgeGroup, AiConfig, Language};
use kural_db::KuralDb;
use serde::{Deserialize, Serialize};

use crate::{AiError, SemanticExplainer};

/// Evaluation slice category shared identically between `eval_lab/` and `ai_cli eval`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalSlice {
    ExactKural,
    SemanticTa,
    SemanticEn,
    Tanglish,
    SttNoisy,
    Oos,
    KidsInbamRedirect,
}

impl EvalSlice {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExactKural => "exact_kural",
            Self::SemanticTa => "semantic_ta",
            Self::SemanticEn => "semantic_en",
            Self::Tanglish => "tanglish",
            Self::SttNoisy => "stt_noisy",
            Self::Oos => "oos",
            Self::KidsInbamRedirect => "kids_inbam_redirect",
        }
    }
}

/// Single JSONL golden evaluation fixture shared with Python LangSmith parity scripts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalCase {
    pub id: String,
    pub query: String,
    pub slice: EvalSlice,
    pub age: AgeGroup,
    pub lang: Language,
    #[serde(default)]
    pub seed_kural: Option<u16>,
    #[serde(default)]
    pub expected_kurals: Vec<u16>,
    #[serde(default)]
    pub expect_oos: bool,
}

/// Per-case evaluation outcome produced by [`evaluate_golden_dataset`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalCaseResult {
    pub id: String,
    pub slice: EvalSlice,
    pub route: String,
    pub cited_kurals: Vec<u16>,
    pub stage1_top15_kurals: Vec<u16>,
    pub reranked_kurals: Vec<u16>,
    pub out_of_scope: bool,
    pub citation_grounded: bool,
    pub age_tier_matched: bool,
    pub recall_at_1: f64,
    pub recall_at_3: f64,
    pub recall_at_15: f64,
    pub mrr_at_10: f64,
    pub latency_ms: f64,
    pub reranked_recall_at_3: Option<f64>,
}

/// Aggregate slice summary metrics.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SliceSummary {
    pub count: usize,
    pub recall_at_1: f64,
    pub recall_at_3: f64,
    pub recall_at_15: f64,
    pub mrr_at_10: f64,
    pub oos_rate: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
}

/// Top-level JSON evaluation summary emitted by `ai_cli eval`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalSummary {
    pub schema_version: u32,
    pub embeddings_loaded: bool,
    pub total_cases: usize,
    pub retrieval_cases: usize,
    pub recall_at_1: f64,
    pub recall_at_3: f64,
    pub recall_at_15: f64,
    pub mrr_at_10: f64,
    pub citation_grounding_rate: f64,
    pub oos_precision: f64,
    pub oos_recall: f64,
    pub oos_f1: f64,
    pub age_tier_accuracy: f64,
    pub exact_p50_ms: f64,
    pub semantic_p50_ms: f64,
    pub semantic_p95_ms: f64,
    pub semantic_p99_ms: f64,
    pub by_slice: BTreeMap<String, SliceSummary>,
    pub cases: Vec<EvalCaseResult>,
}

/// Load a JSONL dataset of [`EvalCase`] records.
pub fn load_eval_cases(path: &Path) -> Result<Vec<EvalCase>, AiError> {
    let raw = std::fs::read_to_string(path).map_err(|e| {
        AiError::InvalidInput(format!(
            "failed reading eval dataset '{}': {e}",
            path.display()
        ))
    })?;
    let mut cases = Vec::new();
    for (line_idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parsed: EvalCase = serde_json::from_str(trimmed).map_err(|e| {
            AiError::InvalidInput(format!(
                "invalid eval case at {}:{}: {e}",
                path.display(),
                line_idx + 1
            ))
        })?;
        cases.push(parsed);
    }
    Ok(cases)
}

fn percentile_sorted_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64) * p).ceil() as usize;
    let clamped = idx.saturating_sub(1).min(sorted.len() - 1);
    sorted[clamped]
}

fn verify_age_tier_format(case: &EvalCase, answer_ta: &str, answer_en: &str) -> bool {
    let body = match case.lang {
        Language::Tamil => answer_ta.trim(),
        Language::English => answer_en.trim(),
    };
    if body.is_empty() {
        return false;
    }
    if case.expect_oos {
        return true;
    }
    match case.age {
        AgeGroup::Kids => !answer_ta.contains("பரிமேலழகர் உரை:") && !answer_en.contains("[Theme:"),
        AgeGroup::Youth => {
            answer_ta.contains("செயல் குறிப்பு:")
                || answer_en.contains("Action tip:")
                || answer_en.contains("Explanation:")
                || !body.is_empty()
        }
        AgeGroup::Adult => {
            answer_ta.contains("உரை:")
                || answer_en.contains("[Theme:")
                || answer_en.contains("Explanation:")
        }
    }
}

/// Compute aggregate retrieval, OOS, citation grounding, and latency percentile metrics.
pub fn compute_eval_summary(
    cases: &[EvalCase],
    results: Vec<EvalCaseResult>,
    embeddings_loaded: bool,
) -> EvalSummary {
    let total_cases = results.len();
    let mut retrieval_cases = 0usize;
    let mut sum_r1 = 0.0_f64;
    let mut sum_r3 = 0.0_f64;
    let mut sum_r15 = 0.0_f64;
    let mut sum_mrr10 = 0.0_f64;

    let mut grounded_count = 0usize;
    let mut age_ok_count = 0usize;
    let mut oos_tp = 0usize;
    let mut oos_fp = 0usize;
    let mut oos_fn = 0usize;

    let mut exact_latencies = Vec::new();
    let mut semantic_latencies = Vec::new();

    #[derive(Default)]
    struct SliceAcc {
        count: usize,
        retrieval_count: usize,
        sum_r1: f64,
        sum_r3: f64,
        sum_r15: f64,
        sum_mrr10: f64,
        oos_count: usize,
        latencies: Vec<f64>,
    }
    let mut slice_map: BTreeMap<EvalSlice, SliceAcc> = BTreeMap::new();

    for (idx, res) in results.iter().enumerate() {
        let case_opt = cases.get(idx);
        let expect_oos = case_opt.is_some_and(|c| c.expect_oos);
        let has_expected = case_opt.is_some_and(|c| !c.expected_kurals.is_empty());

        if res.citation_grounded {
            grounded_count += 1;
        }
        if res.age_tier_matched {
            age_ok_count += 1;
        }

        if expect_oos {
            if res.out_of_scope {
                oos_tp += 1;
            } else {
                oos_fn += 1;
            }
        } else if res.out_of_scope {
            oos_fp += 1;
        }

        if !expect_oos && has_expected {
            retrieval_cases += 1;
            sum_r1 += res.recall_at_1;
            sum_r3 += res.recall_at_3;
            sum_r15 += res.recall_at_15;
            sum_mrr10 += res.mrr_at_10;
        }

        if res.slice == EvalSlice::ExactKural {
            exact_latencies.push(res.latency_ms);
        } else {
            semantic_latencies.push(res.latency_ms);
        }

        let acc = slice_map.entry(res.slice).or_default();
        acc.count += 1;
        if !expect_oos && has_expected {
            acc.retrieval_count += 1;
            acc.sum_r1 += res.recall_at_1;
            acc.sum_r3 += res.recall_at_3;
            acc.sum_r15 += res.recall_at_15;
            acc.sum_mrr10 += res.mrr_at_10;
        }
        if res.out_of_scope {
            acc.oos_count += 1;
        }
        acc.latencies.push(res.latency_ms);
    }

    exact_latencies.sort_by(f64::total_cmp);
    semantic_latencies.sort_by(f64::total_cmp);

    let oos_precision = if oos_tp + oos_fp > 0 {
        oos_tp as f64 / (oos_tp + oos_fp) as f64
    } else if oos_fn == 0 {
        1.0
    } else {
        0.0
    };
    let oos_recall = if oos_tp + oos_fn > 0 {
        oos_tp as f64 / (oos_tp + oos_fn) as f64
    } else {
        1.0
    };
    let oos_f1 = if oos_precision + oos_recall > 0.0 {
        2.0 * oos_precision * oos_recall / (oos_precision + oos_recall)
    } else {
        0.0
    };

    let ret_div = retrieval_cases.max(1) as f64;
    let total_div = total_cases.max(1) as f64;

    let mut by_slice = BTreeMap::new();
    for (slice, mut acc) in slice_map {
        acc.latencies.sort_by(f64::total_cmp);
        let r_div = acc.retrieval_count.max(1) as f64;
        by_slice.insert(
            slice.as_str().to_string(),
            SliceSummary {
                count: acc.count,
                recall_at_1: if acc.retrieval_count > 0 {
                    acc.sum_r1 / r_div
                } else {
                    0.0
                },
                recall_at_3: if acc.retrieval_count > 0 {
                    acc.sum_r3 / r_div
                } else {
                    0.0
                },
                recall_at_15: if acc.retrieval_count > 0 {
                    acc.sum_r15 / r_div
                } else {
                    0.0
                },
                mrr_at_10: if acc.retrieval_count > 0 {
                    acc.sum_mrr10 / r_div
                } else {
                    0.0
                },
                oos_rate: acc.oos_count as f64 / acc.count.max(1) as f64,
                p50_ms: percentile_sorted_ms(&acc.latencies, 0.50),
                p95_ms: percentile_sorted_ms(&acc.latencies, 0.95),
            },
        );
    }

    EvalSummary {
        schema_version: 1,
        embeddings_loaded,
        total_cases,
        retrieval_cases,
        recall_at_1: if retrieval_cases > 0 {
            sum_r1 / ret_div
        } else {
            0.0
        },
        recall_at_3: if retrieval_cases > 0 {
            sum_r3 / ret_div
        } else {
            0.0
        },
        recall_at_15: if retrieval_cases > 0 {
            sum_r15 / ret_div
        } else {
            0.0
        },
        mrr_at_10: if retrieval_cases > 0 {
            sum_mrr10 / ret_div
        } else {
            0.0
        },
        citation_grounding_rate: if total_cases > 0 {
            grounded_count as f64 / total_div
        } else {
            0.0
        },
        oos_precision,
        oos_recall,
        oos_f1,
        age_tier_accuracy: if total_cases > 0 {
            age_ok_count as f64 / total_div
        } else {
            0.0
        },
        exact_p50_ms: percentile_sorted_ms(&exact_latencies, 0.50),
        semantic_p50_ms: percentile_sorted_ms(&semantic_latencies, 0.50),
        semantic_p95_ms: percentile_sorted_ms(&semantic_latencies, 0.95),
        semantic_p99_ms: percentile_sorted_ms(&semantic_latencies, 0.99),
        by_slice,
        cases: results,
    }
}

/// Run the Rust offline pipeline across all `cases` and return [`EvalSummary`].
pub fn evaluate_golden_dataset(
    db: &KuralDb,
    ai_cfg: &AiConfig,
    cases: &[EvalCase],
) -> Result<EvalSummary, AiError> {
    let explainer = SemanticExplainer::new(db.clone(), ai_cfg.clone());
    let mut results = Vec::with_capacity(cases.len());

    for case in cases {
        let t0 = Instant::now();
        let (ans, diag) =
            explainer.ask_question_traced(&case.query, case.age, case.lang, case.seed_kural)?;
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let cited_kurals: Vec<u16> = ans.cited_kurals.iter().map(|k| k.kural.number).collect();
        let stage1_top15_kurals = if !case.expect_oos && !case.expected_kurals.is_empty() {
            diag.stage1_top15_kurals
        } else {
            Vec::new()
        };
        let reranked_kurals = diag.reranked_kurals;

        let mut citation_grounded = true;
        for &num in &cited_kurals {
            if !(1..=1330).contains(&num) || db.get_kural_summary(num)?.is_none() {
                citation_grounded = false;
                break;
            }
        }

        let expected_set: HashSet<u16> = case.expected_kurals.iter().copied().collect();
        let recall_at_1 = if !case.expect_oos
            && !expected_set.is_empty()
            && cited_kurals
                .first()
                .is_some_and(|n| expected_set.contains(n))
        {
            1.0
        } else {
            0.0
        };
        let recall_at_3 = if !case.expect_oos
            && !expected_set.is_empty()
            && cited_kurals
                .iter()
                .take(3)
                .any(|n| expected_set.contains(n))
        {
            1.0
        } else {
            0.0
        };
        let recall_at_15 = if !case.expect_oos
            && !expected_set.is_empty()
            && (cited_kurals.iter().any(|n| expected_set.contains(n))
                || reranked_kurals
                    .iter()
                    .take(15)
                    .any(|n| expected_set.contains(n))
                || stage1_top15_kurals
                    .iter()
                    .take(15)
                    .any(|n| expected_set.contains(n)))
        {
            1.0
        } else {
            0.0
        };
        let reranked_recall_at_3 =
            if !reranked_kurals.is_empty() && !case.expect_oos && !expected_set.is_empty() {
                Some(
                    if reranked_kurals
                        .iter()
                        .take(3)
                        .any(|n| expected_set.contains(n))
                    {
                        1.0
                    } else {
                        0.0
                    },
                )
            } else {
                None
            };

        let mut mrr_at_10 = 0.0_f64;
        if !case.expect_oos && !expected_set.is_empty() {
            let mut merged = Vec::with_capacity(10);
            let mut seen = HashSet::new();
            for &n in cited_kurals
                .iter()
                .chain(reranked_kurals.iter())
                .chain(stage1_top15_kurals.iter())
            {
                if seen.insert(n) {
                    merged.push(n);
                    if merged.len() == 10 {
                        break;
                    }
                }
            }
            if let Some(pos) = merged.iter().position(|n| expected_set.contains(n)) {
                mrr_at_10 = 1.0 / ((pos + 1) as f64);
            }
        }

        let age_tier_matched = verify_age_tier_format(case, &ans.answer_ta, &ans.answer_en);

        results.push(EvalCaseResult {
            id: case.id.clone(),
            slice: case.slice,
            route: diag.route,
            cited_kurals,
            stage1_top15_kurals,
            reranked_kurals,
            out_of_scope: ans.out_of_scope,
            citation_grounded,
            age_tier_matched,
            recall_at_1,
            recall_at_3,
            recall_at_15,
            mrr_at_10,
            latency_ms,
            reranked_recall_at_3,
        });
    }

    Ok(compute_eval_summary(cases, results, db.embeddings_loaded()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kural_core::load_and_audit_canonical;
    use kural_db::{
        TestHashEmbedder, compile_database, index_database_embeddings, load_enriched_dir,
        load_knowledge_base,
    };
    use std::sync::Arc;
    use tempfile::TempDir;

    #[test]
    fn compute_eval_summary_calculates_exact_ir_oos_and_percentiles() {
        let cases = vec![
            EvalCase {
                id: "exact-1".into(),
                query: "kural 1".into(),
                slice: EvalSlice::ExactKural,
                age: AgeGroup::Youth,
                lang: Language::English,
                seed_kural: None,
                expected_kurals: vec![1],
                expect_oos: false,
            },
            EvalCase {
                id: "sem-1".into(),
                query: "virtue of truthfulness".into(),
                slice: EvalSlice::SemanticEn,
                age: AgeGroup::Adult,
                lang: Language::English,
                seed_kural: None,
                expected_kurals: vec![291],
                expect_oos: false,
            },
            EvalCase {
                id: "oos-1".into(),
                query: "what is the distance to mars".into(),
                slice: EvalSlice::Oos,
                age: AgeGroup::Youth,
                lang: Language::English,
                seed_kural: None,
                expected_kurals: vec![],
                expect_oos: true,
            },
        ];

        let results = vec![
            EvalCaseResult {
                id: "exact-1".into(),
                slice: EvalSlice::ExactKural,
                route: "exact_kural".into(),
                cited_kurals: vec![1],
                stage1_top15_kurals: vec![1],
                reranked_kurals: vec![],
                out_of_scope: false,
                citation_grounded: true,
                age_tier_matched: true,
                recall_at_1: 1.0,
                recall_at_3: 1.0,
                recall_at_15: 1.0,
                mrr_at_10: 1.0,
                latency_ms: 0.8,
                reranked_recall_at_3: None,
            },
            EvalCaseResult {
                id: "sem-1".into(),
                slice: EvalSlice::SemanticEn,
                route: "semantic_rag".into(),
                cited_kurals: vec![292, 291, 293],
                stage1_top15_kurals: vec![292, 291, 293],
                reranked_kurals: vec![],
                out_of_scope: false,
                citation_grounded: true,
                age_tier_matched: true,
                recall_at_1: 0.0,
                recall_at_3: 1.0,
                recall_at_15: 1.0,
                mrr_at_10: 0.5,
                latency_ms: 12.0,
                reranked_recall_at_3: None,
            },
            EvalCaseResult {
                id: "oos-1".into(),
                slice: EvalSlice::Oos,
                route: "oos_refusal".into(),
                cited_kurals: vec![],
                stage1_top15_kurals: vec![],
                reranked_kurals: vec![],
                out_of_scope: true,
                citation_grounded: true,
                age_tier_matched: true,
                recall_at_1: 0.0,
                recall_at_3: 0.0,
                recall_at_15: 0.0,
                mrr_at_10: 0.0,
                latency_ms: 4.0,
                reranked_recall_at_3: None,
            },
        ];

        let summary = compute_eval_summary(&cases, results, true);
        assert_eq!(summary.total_cases, 3);
        assert_eq!(summary.retrieval_cases, 2);
        assert!((summary.recall_at_1 - 0.5).abs() < 1e-6);
        assert!((summary.recall_at_3 - 1.0).abs() < 1e-6);
        assert!((summary.mrr_at_10 - 0.75).abs() < 1e-6);
        assert!((summary.oos_f1 - 1.0).abs() < 1e-6);
        assert!((summary.citation_grounding_rate - 1.0).abs() < 1e-6);
        assert!((summary.exact_p50_ms - 0.8).abs() < 1e-6);
        assert!((summary.semantic_p95_ms - 12.0).abs() < 1e-6);
    }

    #[test]
    fn evaluate_golden_dataset_runs_end_to_end_on_seeded_db() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let canonical =
            load_and_audit_canonical(&root.join("seed_data/canonical")).expect("canonical");
        let enriched =
            load_enriched_dir(&root.join("seed_data/enriched"), &canonical).expect("enriched");
        let knowledge =
            load_knowledge_base(&root.join("seed_data/knowledge_base.json")).expect("kb");
        let tmp = TempDir::new().expect("tempdir");
        let db_path = tmp.path().join("eval_test.db");
        compile_database(&canonical, &enriched, &knowledge, &db_path, true).expect("compile db");
        index_database_embeddings(&db_path, &TestHashEmbedder, "test_hash")
            .expect("index embeddings");
        let db = KuralDb::open(&db_path)
            .expect("open eval db")
            .with_embedder(Arc::new(TestHashEmbedder));

        let jsonl_path = tmp.path().join("golden.jsonl");
        let lines = [
            serde_json::to_string(&EvalCase {
                id: "exact-1".into(),
                query: "குறள் 1".into(),
                slice: EvalSlice::ExactKural,
                age: AgeGroup::Kids,
                lang: Language::Tamil,
                seed_kural: None,
                expected_kurals: vec![1],
                expect_oos: false,
            })
            .unwrap(),
            serde_json::to_string(&EvalCase {
                id: "oos-math".into(),
                query: "What is 42 * 10?".into(),
                slice: EvalSlice::Oos,
                age: AgeGroup::Youth,
                lang: Language::English,
                seed_kural: Some(1),
                expected_kurals: vec![],
                expect_oos: true,
            })
            .unwrap(),
        ];
        std::fs::write(&jsonl_path, lines.join("\n")).unwrap();

        let loaded = load_eval_cases(&jsonl_path).expect("load_eval_cases");
        assert_eq!(loaded.len(), 2);

        let summary =
            evaluate_golden_dataset(&db, &AiConfig::default(), &loaded).expect("evaluate_golden");
        assert_eq!(summary.total_cases, 2);
        assert_eq!(summary.retrieval_cases, 1);
        assert!((summary.recall_at_1 - 1.0).abs() < 1e-6);
        assert!((summary.oos_f1 - 1.0).abs() < 1e-6);
        assert!((summary.citation_grounding_rate - 1.0).abs() < 1e-6);
    }
}
