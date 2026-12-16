//! Stage-2 Pure-Rust `tract-onnx` INT8 candidate reranker and bilingual/phonetic/MaxSim feature extractor.

use std::collections::{HashMap, HashSet};
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use kural_core::{KuralSummary, normalize_nfc_trimmed};
use kural_db::{KuralDb, KuralRerankContext, RrfCandidate, TextEmbedder};
use strsim::normalized_damerau_levenshtein;
use tract_onnx::prelude::*;

use crate::AiError;

/// Relative path under `models_dir` for the optional Stage-2 INT8 ONNX reranker.
pub const RERANKER_MODEL_REL_PATH: &str = "reranker/reranker_int8.onnx";

/// Fixed input feature dimension expected by `reranker_int8.onnx` (`[batch, 20]`).
pub const RERANKER_FEATURE_DIM: usize = 20;

type RerankerPlan = Arc<TypedRunnableModel>;

/// Pure-Rust `tract-onnx` INT8 Stage-2 reranker runnable on CPU (`#![forbid(unsafe_code)]`).
#[derive(Clone)]
pub struct Stage2Reranker {
    plan: RerankerPlan,
}

impl std::fmt::Debug for Stage2Reranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stage2Reranker").finish_non_exhaustive()
    }
}

impl Stage2Reranker {
    /// Load `models_dir/reranker/reranker_int8.onnx` if present on disk (`Ok(None)` when absent).
    pub fn try_load_from_models_dir(models_dir: &Path) -> Result<Option<Self>, AiError> {
        let path = models_dir.join(RERANKER_MODEL_REL_PATH);
        if !path.is_file() {
            return Ok(None);
        }
        Self::load_from_path(&path).map(Some)
    }

    /// Load and optimize an INT8 ONNX reranker from a file path via `tract-onnx`.
    pub fn load_from_path(path: &Path) -> Result<Self, AiError> {
        let bytes = std::fs::read(path).map_err(|e| {
            AiError::Inference(format!(
                "failed reading reranker ONNX '{}': {e}",
                path.display()
            ))
        })?;
        Self::load_from_bytes(&bytes)
    }

    /// Load and optimize an INT8 ONNX reranker from raw protobuf bytes via `tract-onnx`.
    pub fn load_from_bytes(bytes: &[u8]) -> Result<Self, AiError> {
        let mut cursor = Cursor::new(bytes);
        let plan = tract_onnx::onnx()
            .model_for_read(&mut cursor)
            .map_err(|e| AiError::Inference(format!("tract-onnx failed loading reranker: {e}")))?
            .into_optimized()
            .map_err(|e| AiError::Inference(format!("tract-onnx failed optimizing reranker: {e}")))?
            .into_runnable()
            .map_err(|e| {
                AiError::Inference(format!("tract-onnx failed preparing reranker: {e}"))
            })?;
        Ok(Self { plan })
    }

    /// Score a batch of `[N, RERANKER_FEATURE_DIM]` candidate feature vectors in `[0.0, 1.0]`.
    pub fn score_batch(
        &self,
        features: &[[f32; RERANKER_FEATURE_DIM]],
    ) -> Result<Vec<f32>, AiError> {
        if features.is_empty() {
            return Ok(Vec::new());
        }
        let batch = features.len();
        let mut flat = Vec::with_capacity(batch * RERANKER_FEATURE_DIM);
        for row in features {
            flat.extend_from_slice(row);
        }
        let tensor = tract_onnx::prelude::tract_ndarray::Array2::from_shape_vec(
            (batch, RERANKER_FEATURE_DIM),
            flat,
        )
        .map_err(|e| AiError::Inference(format!("reranker input shape error: {e}")))?
        .into_tensor();

        let outputs = self
            .plan
            .run(tvec!(tensor.into()))
            .map_err(|e| AiError::Inference(format!("tract-onnx reranker run error: {e}")))?;

        let view = outputs[0]
            .to_plain_array_view::<f32>()
            .map_err(|e| AiError::Inference(format!("reranker output dtype error: {e}")))?;

        let mut scores = Vec::with_capacity(batch);
        for &v in view.iter().take(batch) {
            scores.push(if v.is_finite() { v } else { 0.0 });
        }
        while scores.len() < batch {
            scores.push(0.0);
        }
        Ok(scores)
    }
}

struct RawCandTokens {
    adhikaram: Vec<String>,
    meaning_tags: Vec<String>,
    all: Vec<String>,
    phonetics: Vec<String>,
    trigrams: Vec<[char; 3]>,
}

fn build_candidate_tokens(kural: &KuralSummary, ctx: Option<&KuralRerankContext>) -> RawCandTokens {
    let adhikaram_raw = format!(
        "{} {} {}",
        kural.adhikaram_ta, kural.adhikaram_en, kural.transliteration1
    );
    let adhikaram = dedup_limited_tokens(
        tokenize_simple(&adhikaram_raw).iter().map(String::as_str),
        12,
    );

    let meaning_raw = match ctx {
        Some(c) => format!(
            "{} {} {} {} {} {}",
            kural.translation_en,
            c.explanation_en,
            c.meaning_mu_va,
            c.simple_meaning_en,
            c.simple_meaning_ta,
            c.tags_text
        ),
        None => kural.translation_en.clone(),
    };
    let meaning_tags =
        dedup_limited_tokens(tokenize_simple(&meaning_raw).iter().map(String::as_str), 24);

    let verse_raw = format!(
        "{} {} {} {} {}",
        kural.line1_ta,
        kural.line2_ta,
        kural.transliteration1,
        kural.transliteration2,
        kural.adhikaram_en
    );
    let mut all = Vec::with_capacity(40);
    let mut seen_c = HashSet::new();
    for tok in adhikaram
        .iter()
        .chain(tokenize_simple(&verse_raw).iter())
        .chain(meaning_tags.iter())
    {
        if seen_c.insert(tok.clone()) {
            all.push(tok.clone());
            if all.len() >= 36 {
                break;
            }
        }
    }

    let mut phonetics = Vec::with_capacity(all.len());
    let mut seen_ph = HashSet::new();
    for t in &all {
        let skel = to_phonetic_skeleton(t);
        if !skel.is_empty() && seen_ph.insert(skel.clone()) {
            phonetics.push(skel);
        }
    }

    let trigram_text = format!(
        "{} {} {} {} {} {} {}",
        kural.adhikaram_ta,
        kural.adhikaram_en,
        kural.line1_ta,
        kural.line2_ta,
        kural.transliteration1,
        kural.transliteration2,
        kural.translation_en
    );
    let trigrams = char_trigrams_sorted(&trigram_text.to_ascii_lowercase());

    RawCandTokens {
        adhikaram,
        meaning_tags,
        all,
        phonetics,
        trigrams,
    }
}

struct CachedKuralEntry {
    adhikaram: Vec<String>,
    all: Vec<String>,
    phonetics: Vec<String>,
    trigrams: Vec<[char; 3]>,
    all_ids: Vec<usize>,
    adhikaram_ids: Vec<usize>,
    meaning_ids: Vec<usize>,
}

/// Precomputed per-Kural lexical, phonetic, trigram, and token-vector cache across `1..=1330`
/// eliminating per-query SQLite joins, candidate tokenization, and `embed_batch_f32` calls.
pub struct RerankCorpusCache {
    entries: Vec<Option<CachedKuralEntry>>,
    vocab_index: HashMap<String, usize>,
    vocab_vecs: Vec<f32>,
    dim: usize,
}

impl std::fmt::Debug for RerankCorpusCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RerankCorpusCache")
            .field("vocab_len", &self.vocab_index.len())
            .field("dim", &self.dim)
            .finish_non_exhaustive()
    }
}

impl RerankCorpusCache {
    /// Build a corpus cache across all 1,330 Kurals from `db` once at initialization.
    pub fn build(db: &KuralDb) -> Result<Self, AiError> {
        let mut summaries = Vec::with_capacity(1330);
        for div_id in [1u8, 2u8, 3u8] {
            summaries.extend(db.get_kurals_by_division(div_id)?);
        }
        let all_nums: Vec<u16> = summaries.iter().map(|s| s.number).collect();
        let mut contexts = HashMap::with_capacity(all_nums.len());
        for chunk in all_nums.chunks(450) {
            contexts.extend(db.get_kural_rerank_context(chunk)?);
        }

        let mut vocab_index: HashMap<String, usize> = HashMap::with_capacity(8192);
        let mut vocab_words: Vec<String> = Vec::with_capacity(8192);
        let mut intern = |tok: &str| -> usize {
            if let Some(&id) = vocab_index.get(tok) {
                return id;
            }
            let id = vocab_words.len();
            let owned = tok.to_string();
            vocab_index.insert(owned.clone(), id);
            vocab_words.push(owned);
            id
        };

        let mut entries: Vec<Option<CachedKuralEntry>> = (0..1330).map(|_| None).collect();
        for summary in summaries {
            let idx = usize::from(summary.number.saturating_sub(1));
            if idx >= 1330 {
                continue;
            }
            let raw = build_candidate_tokens(&summary, contexts.get(&summary.number));
            let adhikaram_ids = raw.adhikaram.iter().map(|t| intern(t)).collect();
            let meaning_ids = raw.meaning_tags.iter().map(|t| intern(t)).collect();
            let all_ids = raw.all.iter().map(|t| intern(t)).collect();
            entries[idx] = Some(CachedKuralEntry {
                adhikaram: raw.adhikaram,
                all: raw.all,
                phonetics: raw.phonetics,
                trigrams: raw.trigrams,
                all_ids,
                adhikaram_ids,
                meaning_ids,
            });
        }

        let mut vocab_vecs = Vec::new();
        let mut dim = 0usize;
        if let Some(emb) = db.embedder()
            && !vocab_words.is_empty()
        {
            dim = emb.dim();
            vocab_vecs.resize(vocab_words.len() * dim, 0.0_f32);
            for (chunk_idx, chunk) in vocab_words.chunks(1024).enumerate() {
                if let Ok(vecs) = emb.embed_batch_f32(chunk) {
                    let base = chunk_idx * 1024;
                    for (j, v) in vecs.into_iter().enumerate() {
                        if v.len() == dim {
                            let start = (base + j) * dim;
                            vocab_vecs[start..start + dim].copy_from_slice(&v);
                        }
                    }
                }
            }
        }

        Ok(Self {
            entries,
            vocab_index,
            vocab_vecs,
            dim,
        })
    }

    fn vec_slice(&self, id: usize) -> Option<&[f32]> {
        if self.dim == 0 || self.vocab_vecs.is_empty() {
            return None;
        }
        let start = id * self.dim;
        self.vocab_vecs.get(start..start + self.dim)
    }
}

struct QuerySignals {
    q_tokens: Vec<String>,
    q_phonetics: Vec<String>,
    q_trigrams: Vec<[char; 3]>,
    q_len_norm: f32,
}

fn prepare_query_signals(substantive_tokens: &[String], fallback_query: &str) -> QuerySignals {
    let q_tokens: Vec<String> = if !substantive_tokens.is_empty() {
        dedup_limited_tokens(substantive_tokens.iter().map(String::as_str), 16)
    } else {
        let fallback_toks = tokenize_simple(fallback_query);
        dedup_limited_tokens(fallback_toks.iter().map(String::as_str), 16)
    };
    let q_phonetics: Vec<String> = q_tokens.iter().map(|t| to_phonetic_skeleton(t)).collect();
    let q_joined = q_tokens.join(" ");
    let q_trigrams = char_trigrams_sorted(&q_joined);
    let q_len_norm = (q_tokens.len() as f32 / 10.0).min(1.0);
    QuerySignals {
        q_tokens,
        q_phonetics,
        q_trigrams,
        q_len_norm,
    }
}

struct SlateStats {
    max_vec_cos: f32,
    mean_vec_cos: f32,
    std_vec_cos: f32,
    max_rrf: f32,
    max_bm25: f32,
}

fn compute_slate_stats(candidates: &[RrfCandidate]) -> SlateStats {
    let n_f = candidates.len() as f32;
    let max_vec_cos = candidates
        .iter()
        .map(|c| c.vec_cosine)
        .fold(f32::NEG_INFINITY, f32::max);
    let mean_vec_cos = candidates.iter().map(|c| c.vec_cosine).sum::<f32>() / n_f;
    let var_vec_cos = candidates
        .iter()
        .map(|c| {
            let d = c.vec_cosine - mean_vec_cos;
            d * d
        })
        .sum::<f32>()
        / n_f;
    let std_vec_cos = var_vec_cos.sqrt().max(1e-4);
    let max_rrf = candidates
        .iter()
        .map(|c| c.rrf_score)
        .fold(0.0_f32, f32::max)
        .max(1e-6);
    let max_bm25 = candidates
        .iter()
        .filter_map(|c| c.bm25_score.map(|b| b as f32))
        .fold(0.0_f32, f32::max)
        .max(1e-6);
    SlateStats {
        max_vec_cos,
        mean_vec_cos,
        std_vec_cos,
        max_rrf,
        max_bm25,
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_feature_row(
    cand: &RrfCandidate,
    stats: &SlateStats,
    q_len_norm: f32,
    maxsim_mean: f32,
    maxsim_min: f32,
    maxsim_adhikaram: f32,
    maxsim_meaning: f32,
    exact_cov: f32,
    prefix_cov: f32,
    adhikaram_cov: f32,
    phonetic_mean: f32,
    phonetic_max: f32,
    tri_jaccard: f32,
) -> [f32; RERANKER_FEATURE_DIM] {
    let vec_cos = cand.vec_cosine;
    let vec_delta = (vec_cos - stats.max_vec_cos).clamp(-2.0, 0.0);
    let vec_z = ((vec_cos - stats.mean_vec_cos) / stats.std_vec_cos).clamp(-4.0, 4.0);
    let has_vec = if cand.vec_rank.is_some() { 1.0 } else { 0.0 };
    let inv_vec_rank = cand.vec_rank.map_or(0.0, |r| 1.0 / (r as f32));
    let rrf_norm = (cand.rrf_score / stats.max_rrf).clamp(0.0, 1.0);
    let has_fts = if cand.fts_rank.is_some() { 1.0 } else { 0.0 };
    let inv_fts_rank = cand.fts_rank.map_or(0.0, |r| 1.0 / (r as f32));
    let bm25_norm = cand
        .bm25_score
        .map_or(0.0, |b| ((b as f32) / stats.max_bm25).clamp(0.0, 1.0));
    [
        vec_cos,
        vec_delta,
        vec_z,
        has_vec,
        inv_vec_rank,
        rrf_norm,
        has_fts,
        inv_fts_rank,
        bm25_norm,
        maxsim_mean,
        maxsim_min,
        maxsim_adhikaram,
        maxsim_meaning,
        exact_cov,
        prefix_cov,
        adhikaram_cov,
        phonetic_mean,
        phonetic_max,
        tri_jaccard,
        q_len_norm,
    ]
}

/// Fast-path feature extractor using a precomputed [`RerankCorpusCache`].
/// Produces bit-identical `[N, 20]` feature vectors to [`extract_reranker_features`] in ~0.2 ms.
pub fn extract_reranker_features_cached(
    substantive_tokens: &[String],
    fallback_query: &str,
    candidates: &[RrfCandidate],
    cache: &RerankCorpusCache,
    embedder: Option<&dyn TextEmbedder>,
) -> Vec<[f32; RERANKER_FEATURE_DIM]> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let qs = prepare_query_signals(substantive_tokens, fallback_query);
    let stats = compute_slate_stats(candidates);

    let mut owned_missing_vecs: Vec<Vec<f32>> = Vec::new();
    let mut missing_tokens: Vec<String> = Vec::new();
    let mut q_lookup: Vec<(Option<usize>, Option<usize>)> = Vec::with_capacity(qs.q_tokens.len());
    for qt in &qs.q_tokens {
        if let Some(&id) = cache.vocab_index.get(qt) {
            q_lookup.push((Some(id), None));
        } else {
            let m_idx = missing_tokens.len();
            missing_tokens.push(qt.clone());
            q_lookup.push((None, Some(m_idx)));
        }
    }
    if !missing_tokens.is_empty()
        && let Some(emb) = embedder
        && let Ok(vecs) = emb.embed_batch_f32(&missing_tokens)
    {
        owned_missing_vecs = vecs;
    }

    let q_vecs: Vec<Option<&[f32]>> = q_lookup
        .iter()
        .map(|&(vocab_opt, miss_opt)| match (vocab_opt, miss_opt) {
            (Some(id), _) => cache.vec_slice(id),
            (None, Some(m_idx)) => owned_missing_vecs.get(m_idx).map(Vec::as_slice),
            (None, None) => None,
        })
        .collect();

    let mut out = Vec::with_capacity(candidates.len());
    let mut c_vecs_buf: Vec<&[f32]> = Vec::with_capacity(40);
    for cand in candidates {
        let Some(entry) = usize::from(cand.kural.number.saturating_sub(1))
            .checked_sub(0)
            .and_then(|idx| cache.entries.get(idx))
            .and_then(|opt| opt.as_ref())
        else {
            out.push([0.0; RERANKER_FEATURE_DIM]);
            continue;
        };

        fill_cached_vecs(cache, &entry.all_ids, &mut c_vecs_buf);
        let (maxsim_mean, maxsim_min) = compute_maxsim_slices(&q_vecs, &c_vecs_buf);
        fill_cached_vecs(cache, &entry.adhikaram_ids, &mut c_vecs_buf);
        let (maxsim_adhikaram, _) = compute_maxsim_slices(&q_vecs, &c_vecs_buf);
        fill_cached_vecs(cache, &entry.meaning_ids, &mut c_vecs_buf);
        let (maxsim_meaning, _) = compute_maxsim_slices(&q_vecs, &c_vecs_buf);

        let (exact_cov, prefix_cov) = token_coverages(&qs.q_tokens, &entry.all);
        let (_, adhikaram_cov) = token_coverages(&qs.q_tokens, &entry.adhikaram);
        let (phonetic_mean, phonetic_max) =
            compute_phonetic_similarity(&qs.q_phonetics, &entry.phonetics);
        let tri_jaccard = jaccard_trigrams_sorted(&qs.q_trigrams, &entry.trigrams);

        out.push(assemble_feature_row(
            cand,
            &stats,
            qs.q_len_norm,
            maxsim_mean,
            maxsim_min,
            maxsim_adhikaram,
            maxsim_meaning,
            exact_cov,
            prefix_cov,
            adhikaram_cov,
            phonetic_mean,
            phonetic_max,
            tri_jaccard,
        ));
    }
    out
}

fn fill_cached_vecs<'a>(cache: &'a RerankCorpusCache, ids: &[usize], buf: &mut Vec<&'a [f32]>) {
    buf.clear();
    for &id in ids {
        if let Some(s) = cache.vec_slice(id) {
            buf.push(s);
        }
    }
}

/// Extract deterministic `[N, 20]` Stage-2 reranking features for up to `N` RRF candidates.
///
/// Shared directly between `crates/kural-ai` runtime reranking and `crates/kural-lab` training
/// so offline training and online inference observe identical feature distributions.
pub fn extract_reranker_features(
    substantive_tokens: &[String],
    fallback_query: &str,
    candidates: &[RrfCandidate],
    contexts: &HashMap<u16, KuralRerankContext>,
    embedder: Option<&dyn TextEmbedder>,
) -> Vec<[f32; RERANKER_FEATURE_DIM]> {
    if candidates.is_empty() {
        return Vec::new();
    }

    let qs = prepare_query_signals(substantive_tokens, fallback_query);
    let stats = compute_slate_stats(candidates);

    let mut per_cand = Vec::with_capacity(candidates.len());
    let mut unique_word_set: HashSet<String> = HashSet::new();
    let mut unique_words: Vec<String> = Vec::new();
    let mut push_unique = |tok: &str| {
        if tok.chars().count() >= 2 && unique_word_set.insert(tok.to_string()) {
            unique_words.push(tok.to_string());
        }
    };

    for qt in &qs.q_tokens {
        push_unique(qt);
    }

    for cand in candidates {
        let ctoks = build_candidate_tokens(&cand.kural, contexts.get(&cand.kural.number));
        for t in ctoks.all.iter().chain(ctoks.meaning_tags.iter()) {
            push_unique(t);
        }
        per_cand.push(ctoks);
    }

    // One batched token encoding pass across query + all candidates
    let word_vecs: HashMap<String, Vec<f32>> = match embedder {
        Some(emb) if !unique_words.is_empty() => match emb.embed_batch_f32(&unique_words) {
            Ok(vecs) => unique_words.into_iter().zip(vecs).collect(),
            Err(_) => HashMap::new(),
        },
        _ => HashMap::new(),
    };

    let q_vecs: Vec<Option<&[f32]>> = qs
        .q_tokens
        .iter()
        .map(|qt| word_vecs.get(qt).map(Vec::as_slice))
        .collect();

    let mut out = Vec::with_capacity(candidates.len());
    for (cand, ctoks) in candidates.iter().zip(per_cand.iter()) {
        let (maxsim_mean, maxsim_min) = compute_maxsim(&q_vecs, &ctoks.all, &word_vecs);
        let (maxsim_adhikaram, _) = compute_maxsim(&q_vecs, &ctoks.adhikaram, &word_vecs);
        let (maxsim_meaning, _) = compute_maxsim(&q_vecs, &ctoks.meaning_tags, &word_vecs);

        let (exact_cov, prefix_cov) = token_coverages(&qs.q_tokens, &ctoks.all);
        let (_, adhikaram_cov) = token_coverages(&qs.q_tokens, &ctoks.adhikaram);
        let (phonetic_mean, phonetic_max) =
            compute_phonetic_similarity(&qs.q_phonetics, &ctoks.phonetics);
        let tri_jaccard = jaccard_trigrams_sorted(&qs.q_trigrams, &ctoks.trigrams);

        out.push(assemble_feature_row(
            cand,
            &stats,
            qs.q_len_norm,
            maxsim_mean,
            maxsim_min,
            maxsim_adhikaram,
            maxsim_meaning,
            exact_cov,
            prefix_cov,
            adhikaram_cov,
            phonetic_mean,
            phonetic_max,
            tri_jaccard,
        ));
    }
    out
}

fn compute_maxsim(
    q_vecs: &[Option<&[f32]>],
    cand_tokens: &[String],
    word_vecs: &HashMap<String, Vec<f32>>,
) -> (f32, f32) {
    if q_vecs.is_empty() || cand_tokens.is_empty() || word_vecs.is_empty() {
        return (0.0, 0.0);
    }
    let c_vecs: Vec<&[f32]> = cand_tokens
        .iter()
        .filter_map(|t| word_vecs.get(t).map(Vec::as_slice))
        .collect();
    compute_maxsim_slices(q_vecs, &c_vecs)
}

fn compute_maxsim_slices(q_vecs: &[Option<&[f32]>], c_vecs: &[&[f32]]) -> (f32, f32) {
    if q_vecs.is_empty() || c_vecs.is_empty() {
        return (0.0, 0.0);
    }

    let mut sum = 0.0_f32;
    let mut min_v = f32::INFINITY;
    let mut count = 0usize;
    for q_opt in q_vecs {
        let Some(qv) = q_opt else {
            continue;
        };
        let mut best = -1.0_f32;
        for &cv in c_vecs {
            let dot: f32 = qv.iter().zip(cv.iter()).map(|(&a, &b)| a * b).sum();
            if dot > best {
                best = dot;
            }
        }
        if best > -1.0 {
            sum += best;
            if best < min_v {
                min_v = best;
            }
            count += 1;
        }
    }
    if count == 0 {
        (0.0, 0.0)
    } else {
        (sum / (count as f32), min_v)
    }
}

fn token_coverages(q_tokens: &[String], hay_tokens: &[String]) -> (f32, f32) {
    if q_tokens.is_empty() || hay_tokens.is_empty() {
        return (0.0, 0.0);
    }
    let mut exact = 0usize;
    let mut prefix = 0usize;
    for q in q_tokens {
        let mut q_iter = q.char_indices();
        let q_ge_3 = q_iter.nth(2).is_some();
        let fifth = q.char_indices().nth(5).map(|(b, _)| &q[..b]);
        let mut is_exact = false;
        let mut is_prefix = false;
        for h in hay_tokens {
            if h == q {
                is_exact = true;
                is_prefix = true;
                break;
            }
            if !is_prefix
                && ((q_ge_3 && h.starts_with(q.as_str()))
                    || (fifth.is_some_and(|stem| {
                        h.char_indices().nth(4).is_some() && h.starts_with(stem)
                    })))
            {
                is_prefix = true;
            }
        }
        if is_exact {
            exact += 1;
        }
        if is_prefix {
            prefix += 1;
        }
    }
    let n = q_tokens.len() as f32;
    (exact as f32 / n, prefix as f32 / n)
}

#[inline]
fn normalized_dl_ascii_stack(a: &[u8], b: &[u8]) -> Option<f32> {
    const MAX_LEN: usize = 40;
    let m = a.len();
    let n = b.len();
    if m > MAX_LEN || n > MAX_LEN {
        return None;
    }
    if m == 0 && n == 0 {
        return Some(1.0);
    }
    if m == 0 || n == 0 {
        return Some(0.0);
    }
    let stride = n + 2;
    let max_dist = m + n;
    let mut d = [0u16; (MAX_LEN + 2) * (MAX_LEN + 2)];
    let mut da = [0u8; 128];
    d[0] = max_dist as u16;
    for i in 0..=m {
        d[(i + 1) * stride + 1] = i as u16;
        d[(i + 1) * stride] = max_dist as u16;
    }
    for j in 0..=n {
        d[stride + j + 1] = j as u16;
        d[j + 1] = max_dist as u16;
    }
    for i in 1..=m {
        let mut db = 0usize;
        let ai = a[i - 1];
        if ai >= 128 {
            return None;
        }
        for j in 1..=n {
            let bj = b[j - 1];
            if bj >= 128 {
                return None;
            }
            let i1 = usize::from(da[bj as usize]);
            let j1 = db;
            let cost = if ai == bj {
                db = j;
                0u16
            } else {
                1u16
            };
            let sub = d[i * stride + j] + cost;
            let ins = d[(i + 1) * stride + j] + 1;
            let del = d[i * stride + j + 1] + 1;
            let trans = d[i1 * stride + j1] + ((i - i1 - 1 + 1 + j - j1 - 1) as u16);
            d[(i + 1) * stride + j + 1] = sub.min(ins).min(del).min(trans);
        }
        da[ai as usize] = i as u8;
    }
    let dist = usize::from(d[(m + 1) * stride + n + 1]);
    let max_len = m.max(n);
    Some(1.0 - (dist as f32 / max_len as f32))
}

#[inline]
fn normalized_dl_fast(qp: &str, cp: &str) -> f32 {
    if qp == cp {
        return 1.0;
    }
    if qp.is_ascii()
        && cp.is_ascii()
        && let Some(score) = normalized_dl_ascii_stack(qp.as_bytes(), cp.as_bytes())
    {
        return score;
    }
    normalized_damerau_levenshtein(qp, cp) as f32
}

fn compute_phonetic_similarity(q_phonetics: &[String], cand_phonetics: &[String]) -> (f32, f32) {
    if q_phonetics.is_empty() || cand_phonetics.is_empty() {
        return (0.0, 0.0);
    }
    let mut sum = 0.0_f32;
    let mut max_sim = 0.0_f32;
    let mut count = 0usize;
    for qp in q_phonetics {
        let q_len = qp.len();
        if q_len < 2 {
            continue;
        }
        let mut best = 0.0_f32;
        for cp in cand_phonetics {
            let c_len = cp.len();
            if c_len < 2 {
                continue;
            }
            // Damerau-Levenshtein normalized similarity <= min(len)/max(len); skip dominated pairs.
            let len_ub = (q_len.min(c_len) as f32) / (q_len.max(c_len) as f32);
            if len_ub <= best {
                continue;
            }
            let sim = normalized_dl_fast(qp, cp);
            if sim > best {
                best = sim;
                if best >= 0.999 {
                    break;
                }
            }
        }
        sum += best;
        if best > max_sim {
            max_sim = best;
        }
        count += 1;
    }
    if count == 0 {
        (0.0, 0.0)
    } else {
        (sum / (count as f32), max_sim)
    }
}

fn is_tamil_mark(c: char) -> bool {
    ('\u{0B82}'..='\u{0BCD}').contains(&c) || c == '\u{0BD7}'
}

fn is_tok_char(c: char) -> bool {
    c.is_alphanumeric() || is_tamil_mark(c)
}

fn tokenize_simple(raw: &str) -> Vec<String> {
    let norm = normalize_nfc_trimmed(raw);
    norm.split(|c: char| !is_tok_char(c))
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| s.chars().count() >= 2)
        .collect()
}

fn dedup_limited_tokens<'a>(iter: impl Iterator<Item = &'a str>, limit: usize) -> Vec<String> {
    let mut out = Vec::with_capacity(limit);
    let mut seen = HashSet::new();
    for tok in iter {
        let lower = tok.to_ascii_lowercase();
        if lower.chars().count() >= 2 && seen.insert(lower.clone()) {
            out.push(lower);
            if out.len() >= limit {
                break;
            }
        }
    }
    out
}

fn char_trigrams_sorted(text: &str) -> Vec<[char; 3]> {
    let chars: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
    let mut trigrams: Vec<[char; 3]> = chars.windows(3).map(|w| [w[0], w[1], w[2]]).collect();
    trigrams.sort_unstable();
    trigrams.dedup();
    trigrams
}

fn jaccard_trigrams_sorted(a: &[[char; 3]], b: &[[char; 3]]) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let union = a.len() + b.len() - inter;
    if union == 0 {
        0.0
    } else {
        inter as f32 / union as f32
    }
}

/// Convert Tamil or Romanized Tanglish into a coarse phonetic skeleton so colloquial spellings
/// (`kovam`, `malai`, `anbu`, `ezhaigal`) align cleanly with canonical `transliteration1/2` and Tamil script.
pub fn to_phonetic_skeleton(token: &str) -> String {
    let has_tamil = token
        .chars()
        .any(|c| ('\u{0B80}'..='\u{0BFF}').contains(&c));
    let roman = if has_tamil {
        tamil_to_coarse_roman(token)
    } else {
        token.to_ascii_lowercase()
    };

    let mut s = roman
        .replace("aa", "a")
        .replace("ee", "i")
        .replace("ii", "i")
        .replace("oo", "u")
        .replace("uu", "u")
        .replace("ae", "e")
        .replace("zh", "l")
        .replace("sh", "s")
        .replace("ch", "s")
        .replace("th", "t")
        .replace("dh", "t")
        .replace("ndh", "nt")
        .replace("bh", "p")
        .replace("ph", "p")
        .replace("gh", "k")
        .replace("kh", "k");

    // Map Tamil voiced/lenited colloquial variants to a canonical skeleton
    let mut mapped = String::with_capacity(s.len());
    for (idx, ch) in s.chars().enumerate() {
        let norm_c = match ch {
            'z' => 'l',
            'd' => 't',
            'g' => 'k',
            'b' | 'f' => 'p',
            'c' => 's',
            'v' if idx > 0 => 'p',
            other if other.is_ascii_alphanumeric() => other,
            _ => continue,
        };
        if !mapped.ends_with(norm_c) {
            mapped.push(norm_c);
        }
    }
    s = mapped;
    s
}

fn tamil_to_coarse_roman(token: &str) -> String {
    let chars: Vec<char> = token.chars().collect();
    let mut out = String::with_capacity(chars.len() * 2);
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if let Some(v) = tamil_vowel(ch) {
            out.push_str(v);
            i += 1;
            continue;
        }
        if ch == 'ஃ' {
            out.push('h');
            i += 1;
            continue;
        }
        if let Some(c) = tamil_consonant(ch) {
            out.push_str(c);
            let next = chars.get(i + 1).copied();
            if next == Some('\u{0BCD}') {
                i += 2;
            } else if let Some(vs) = next.and_then(tamil_vowel_sign) {
                out.push_str(vs);
                i += 2;
            } else {
                out.push('a');
                i += 1;
            }
            continue;
        }
        if let Some(vs) = tamil_vowel_sign(ch) {
            out.push_str(vs);
        } else if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        }
        i += 1;
    }
    out
}

const fn tamil_vowel(c: char) -> Option<&'static str> {
    match c {
        'அ' => Some("a"),
        'ஆ' => Some("aa"),
        'இ' => Some("i"),
        'ஈ' => Some("ee"),
        'உ' => Some("u"),
        'ஊ' => Some("uu"),
        'எ' => Some("e"),
        'ஏ' => Some("ae"),
        'ஐ' => Some("ai"),
        'ஒ' => Some("o"),
        'ஓ' => Some("o"),
        'ஔ' => Some("au"),
        _ => None,
    }
}

const fn tamil_vowel_sign(c: char) -> Option<&'static str> {
    match c {
        'ா' => Some("aa"),
        'ி' => Some("i"),
        'ீ' => Some("ee"),
        'ு' => Some("u"),
        'ூ' => Some("uu"),
        'ெ' => Some("e"),
        'ே' => Some("ae"),
        'ை' => Some("ai"),
        'ொ' => Some("o"),
        'ோ' => Some("o"),
        'ௌ' => Some("au"),
        _ => None,
    }
}

const fn tamil_consonant(c: char) -> Option<&'static str> {
    match c {
        'க' => Some("k"),
        'ங' => Some("ng"),
        'ச' => Some("s"),
        'ஞ' => Some("nj"),
        'ட' => Some("t"),
        'ண' => Some("n"),
        'த' => Some("th"),
        'ந' => Some("n"),
        'ப' => Some("p"),
        'ம' => Some("m"),
        'ய' => Some("y"),
        'ர' => Some("r"),
        'ல' => Some("l"),
        'வ' => Some("v"),
        'ழ' => Some("zh"),
        'ள' => Some("l"),
        'ற' => Some("r"),
        'ன' => Some("n"),
        'ஜ' => Some("j"),
        'ஷ' => Some("sh"),
        'ஸ' => Some("s"),
        'ஹ' => Some("h"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phonetic_skeleton_aligns_tamil_and_tanglish_variants() {
        assert_eq!(to_phonetic_skeleton("கோபம்"), to_phonetic_skeleton("kovam"));
        assert_eq!(to_phonetic_skeleton("மழை"), to_phonetic_skeleton("mazhai"));
        assert_eq!(to_phonetic_skeleton("அன்பு"), to_phonetic_skeleton("anbu"));
    }

    #[test]
    fn cached_and_uncached_feature_extraction_match_exactly() {
        use kural_core::load_and_audit_canonical;
        use kural_db::{
            TestHashEmbedder, compile_database, index_database_embeddings, load_enriched_dir,
            load_knowledge_base, resolve_db_path,
        };
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let db_path = tmp.path().join("cache_parity.db");
        if let Ok(existing) = resolve_db_path(None) {
            std::fs::copy(existing, &db_path).expect("copy db");
        } else {
            let canonical =
                load_and_audit_canonical(&root.join("seed_data/canonical")).expect("canonical");
            let enriched =
                load_enriched_dir(&root.join("seed_data/enriched"), &canonical).expect("enriched");
            let kb = load_knowledge_base(&root.join("seed_data/knowledge_base.json")).expect("kb");
            compile_database(&canonical, &enriched, &kb, &db_path, true).expect("compile");
        }
        let embedder = TestHashEmbedder;
        index_database_embeddings(&db_path, &embedder, "test_hash").expect("index");
        let db = KuralDb::open(&db_path)
            .expect("open")
            .with_embedder(Arc::new(embedder));
        let cache = RerankCorpusCache::build(&db).expect("build cache");
        let outcome = db
            .search_hybrid_rrf_candidates("kindness love", None, 0.0, 60.0, 15, None)
            .expect("rrf");
        assert!(!outcome.candidates.is_empty());
        let nums: Vec<u16> = outcome.candidates.iter().map(|c| c.kural.number).collect();
        let contexts = db.get_kural_rerank_context(&nums).expect("ctx");
        let toks = vec!["kindness".to_string(), "love".to_string()];
        let uncached = extract_reranker_features(
            &toks,
            "kindness love",
            &outcome.candidates,
            &contexts,
            db.embedder(),
        );
        let cached = extract_reranker_features_cached(
            &toks,
            "kindness love",
            &outcome.candidates,
            &cache,
            db.embedder(),
        );
        assert_eq!(uncached.len(), cached.len());
        for (row_a, row_b) in uncached.iter().zip(cached.iter()) {
            for (feat_idx, (&a, &b)) in row_a.iter().zip(row_b.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-6,
                    "mismatch at feat[{feat_idx}]: {a} vs {b}"
                );
            }
        }
        for (a, b) in [
            ("kopam", "kovam"),
            ("mazhai", "malai"),
            ("anbu", "anpu"),
            ("kadavul", "kadavul"),
            ("thottanaith", "tottanait"),
        ] {
            let fast = normalized_dl_fast(a, b);
            let ref_s = normalized_damerau_levenshtein(a, b) as f32;
            assert!(
                (fast - ref_s).abs() <= 1e-6,
                "dl mismatch {a}/{b}: {fast} vs {ref_s}"
            );
        }
    }
}
