//! Pure-Rust Candle CPU trainer for the Stage-2 INT8 ONNX Reranker (`[batch, 20] -> [batch, 1]`).
//!
//! Strictly leak-free: trains exclusively on `eval_lab/train/artifacts/{train,val}_pairs.jsonl`
//! against `data/thirukkural.db` and `models/embeddings` using the exact same Stage-1 RRF
//! candidate retrieval and `kural_ai::reranker::extract_reranker_features` used at runtime.

use crate::corpus::{ContrastivePair, RUST_STOP_AND_META};
use crate::onnx_export::{
    FloatLinearLayer, MlpOnnxSpec, encode_mlp_int8_onnx, export_and_verify_mlp_int8_onnx,
};
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor, Var};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, ops::log_softmax};
use kural_ai::{
    RERANKER_FEATURE_DIM, RerankCorpusCache, Stage2Reranker, extract_reranker_features_cached,
};
use kural_db::KuralDb;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;
use unicode_normalization::UnicodeNormalization;

#[derive(Debug, Clone)]
pub struct RerankerTrainConfig {
    pub epochs: usize,
    pub batch_slates: usize,
    pub lr: f64,
    pub hidden1: usize,
    pub hidden2: usize,
    pub top_k: usize,
    pub blend_alpha: f32,
    pub max_train_slates: usize,
    pub max_val_slates: usize,
    pub seed: u64,
}

impl Default for RerankerTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 40,
            batch_slates: 64,
            lr: 0.008,
            hidden1: 48,
            hidden2: 24,
            top_k: 15,
            blend_alpha: 0.65,
            max_train_slates: 6000,
            max_val_slates: 1500,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankerTrainReport {
    pub train_slates: usize,
    pub val_slates: usize,
    pub val_stage1_r1: f64,
    pub val_stage1_mrr10: f64,
    pub val_reranked_int8_r1: f64,
    pub val_reranked_int8_r3: f64,
    pub val_reranked_int8_mrr10: f64,
    pub onnx_parity_max_diff: f32,
    pub out_onnx_path: String,
    pub elapsed_sec: f64,
}

struct CandidateSlate {
    features: Vec<f32>, // [slate_len * RERANKER_FEATURE_DIM]
    rrf_norms: Vec<f32>,
    slate_len: usize,
    target_pos: usize,
}

fn prepare_query_for_stage1(raw: &str, stop_set: &HashSet<&str>) -> Option<(String, Vec<String>)> {
    let norm: String = raw.trim().nfc().collect();
    let mut substantive = Vec::new();
    for part in norm.split(|c: char| {
        !c.is_alphanumeric() && !('\u{0B82}'..='\u{0BCD}').contains(&c) && c != '\u{0BD7}'
    }) {
        let lower = part.to_ascii_lowercase();
        if lower.chars().count() >= 2
            && !lower.chars().all(|c| c.is_ascii_digit())
            && !stop_set.contains(lower.as_str())
        {
            substantive.push(lower);
        }
    }
    if substantive.is_empty() {
        return None;
    }
    let q = substantive.join(" ");
    Some((q, substantive))
}

fn read_pairs_stratified(path: &Path, limit: usize, seed: u64) -> Result<Vec<ContrastivePair>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading contrastive pairs {}", path.display()))?;
    let mut by_bucket: HashMap<&'static str, Vec<ContrastivePair>> = HashMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let p: ContrastivePair = serde_json::from_str(trimmed)?;
        let bucket = if p.modality.starts_with("tanglish") {
            "tanglish"
        } else if p.modality.starts_with("english") {
            "english"
        } else if p.modality.starts_with("stt_") {
            "stt"
        } else {
            "tamil"
        };
        by_bucket.entry(bucket).or_default().push(p);
    }

    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = Vec::new();
    let per_bucket = (limit / 4).max(1);
    for bucket in ["tanglish", "english", "stt", "tamil"] {
        if let Some(list) = by_bucket.get_mut(bucket) {
            list.shuffle(&mut rng);
            out.extend(list.iter().take(per_bucket).cloned());
        }
    }
    out.shuffle(&mut rng);
    out.truncate(limit);
    Ok(out)
}

fn collect_slates(
    db: &KuralDb,
    cache: &RerankCorpusCache,
    pairs: &[ContrastivePair],
    top_k: usize,
) -> Result<(Vec<CandidateSlate>, f64, f64)> {
    let stop_set: HashSet<&str> = RUST_STOP_AND_META.iter().copied().collect();
    let mut slates = Vec::new();
    let mut stage1_r1 = 0usize;
    let mut stage1_mrr10 = 0.0_f64;
    let mut evaluated = 0usize;

    for pair in pairs {
        let Some((kural_q, sub_toks)) = prepare_query_for_stage1(&pair.query, &stop_set) else {
            continue;
        };
        let stage1 = db.search_hybrid_rrf_candidates(&kural_q, None, 0.25, 60.0, top_k, None)?;
        if stage1.candidates.len() < 2 {
            continue;
        }
        evaluated += 1;
        let Some(target_pos) = stage1
            .candidates
            .iter()
            .position(|c| c.kural.number == pair.kural_number)
        else {
            continue;
        };

        if target_pos == 0 {
            stage1_r1 += 1;
        }
        if target_pos < 10 {
            stage1_mrr10 += 1.0 / ((target_pos + 1) as f64);
        }

        let feats = extract_reranker_features_cached(
            &sub_toks,
            &kural_q,
            &stage1.candidates,
            cache,
            db.embedder(),
        );
        let max_rrf = stage1.max_rrf_score.max(1e-6);
        let rrf_norms: Vec<f32> = stage1
            .candidates
            .iter()
            .map(|c| (c.rrf_score / max_rrf).clamp(0.0, 1.0))
            .collect();

        let mut flat = Vec::with_capacity(feats.len() * RERANKER_FEATURE_DIM);
        for row in feats {
            flat.extend_from_slice(&row);
        }
        slates.push(CandidateSlate {
            features: flat,
            rrf_norms,
            slate_len: stage1.candidates.len(),
            target_pos,
        });
    }

    let denom = evaluated.max(1) as f64;
    Ok((slates, stage1_r1 as f64 / denom, stage1_mrr10 / denom))
}

fn ste_per_col_i8(w: &Tensor, in_dim: usize, out_dim: usize) -> candle_core::Result<Tensor> {
    let abs_max = w.abs()?.max_keepdim(0)?;
    let scales = (abs_max / 127.0_f64)?.maximum(1e-12_f32)?;
    let q = w
        .broadcast_div(&scales)?
        .round()?
        .clamp(-127.0_f32, 127.0_f32)?;
    let deq = q.broadcast_mul(&scales)?;
    let _ = (in_dim, out_dim);
    w.add(&deq.sub(w)?.detach())
}

struct MlpVars {
    w1: Var,
    b1: Var,
    w2: Var,
    b2: Var,
    w3: Var,
    b3: Var,
    h1: usize,
    h2: usize,
}

impl MlpVars {
    fn new(in_dim: usize, h1: usize, h2: usize, seed: u64) -> Result<Self> {
        let mut rng = StdRng::seed_from_u64(seed);
        let init = |rows: usize, cols: usize, rng: &mut StdRng| -> Result<Var> {
            use rand::Rng;
            let bound = (2.0_f32 / (rows as f32)).sqrt();
            let data: Vec<f32> = (0..rows * cols)
                .map(|_| (rng.random::<f32>() * 2.0 - 1.0) * bound)
                .collect();
            Ok(Var::from_vec(data, (rows, cols), &Device::Cpu)?)
        };
        Ok(Self {
            w1: init(in_dim, h1, &mut rng)?,
            b1: Var::zeros((1, h1), DType::F32, &Device::Cpu)?,
            w2: init(h1, h2, &mut rng)?,
            b2: Var::zeros((1, h2), DType::F32, &Device::Cpu)?,
            w3: init(h2, 1, &mut rng)?,
            b3: Var::zeros((1, 1), DType::F32, &Device::Cpu)?,
            h1,
            h2,
        })
    }

    fn all_vars(&self) -> Vec<Var> {
        vec![
            self.w1.clone(),
            self.b1.clone(),
            self.w2.clone(),
            self.b2.clone(),
            self.w3.clone(),
            self.b3.clone(),
        ]
    }

    fn forward_logits(&self, x: &Tensor, use_ste: bool) -> candle_core::Result<Tensor> {
        let w1 = if use_ste {
            ste_per_col_i8(self.w1.as_tensor(), RERANKER_FEATURE_DIM, self.h1)?
        } else {
            self.w1.as_tensor().clone()
        };
        let w2 = if use_ste {
            ste_per_col_i8(self.w2.as_tensor(), self.h1, self.h2)?
        } else {
            self.w2.as_tensor().clone()
        };
        let w3 = if use_ste {
            ste_per_col_i8(self.w3.as_tensor(), self.h2, 1)?
        } else {
            self.w3.as_tensor().clone()
        };

        let h1 = x.matmul(&w1)?.broadcast_add(self.b1.as_tensor())?.relu()?;
        let h2 = h1.matmul(&w2)?.broadcast_add(self.b2.as_tensor())?.relu()?;
        h2.matmul(&w3)?.broadcast_add(self.b3.as_tensor())
    }

    fn to_onnx_spec(&self) -> Result<MlpOnnxSpec> {
        Ok(MlpOnnxSpec {
            in_dim: RERANKER_FEATURE_DIM,
            layers: vec![
                FloatLinearLayer {
                    in_dim: RERANKER_FEATURE_DIM,
                    out_dim: self.h1,
                    weights: self.w1.as_tensor().flatten_all()?.to_vec1()?,
                    bias: self.b1.as_tensor().flatten_all()?.to_vec1()?,
                },
                FloatLinearLayer {
                    in_dim: self.h1,
                    out_dim: self.h2,
                    weights: self.w2.as_tensor().flatten_all()?.to_vec1()?,
                    bias: self.b2.as_tensor().flatten_all()?.to_vec1()?,
                },
                FloatLinearLayer {
                    in_dim: self.h2,
                    out_dim: 1,
                    weights: self.w3.as_tensor().flatten_all()?.to_vec1()?,
                    bias: self.b3.as_tensor().flatten_all()?.to_vec1()?,
                },
            ],
            apply_final_sigmoid: true,
        })
    }
}

fn eval_spec_int8_on_slates(
    spec: &MlpOnnxSpec,
    slates: &[CandidateSlate],
    blend_alpha: f32,
) -> Result<(f64, f64, f64)> {
    let bytes = encode_mlp_int8_onnx(spec)?;
    let reranker = Stage2Reranker::load_from_bytes(&bytes)?;
    let mut r1 = 0usize;
    let mut r3 = 0usize;
    let mut mrr10 = 0.0_f64;

    for slate in slates {
        let mut rows = Vec::with_capacity(slate.slate_len);
        for k in 0..slate.slate_len {
            let mut arr = [0.0_f32; RERANKER_FEATURE_DIM];
            arr.copy_from_slice(
                &slate.features[k * RERANKER_FEATURE_DIM..(k + 1) * RERANKER_FEATURE_DIM],
            );
            rows.push(arr);
        }
        let scores = reranker.score_batch(&rows)?;
        let mut order: Vec<(usize, f32)> = (0..slate.slate_len)
            .map(|k| {
                let blended = blend_alpha * scores[k] + (1.0 - blend_alpha) * slate.rrf_norms[k];
                (k, blended)
            })
            .collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
        if let Some(rank) = order.iter().position(|&(k, _)| k == slate.target_pos) {
            if rank == 0 {
                r1 += 1;
            }
            if rank < 3 {
                r3 += 1;
            }
            if rank < 10 {
                mrr10 += 1.0 / ((rank + 1) as f64);
            }
        }
    }
    let n = slates.len().max(1) as f64;
    Ok((r1 as f64 / n, r3 as f64 / n, mrr10 / n))
}

/// Train the Stage-2 INT8 ONNX reranker in pure Rust (`candle-core` + `candle-nn`) and export
/// `models/reranker/reranker_int8.onnx` with `tract-onnx` verification.
pub fn train_and_export_reranker(
    db_path: &Path,
    models_dir: &Path,
    artifacts_dir: &Path,
    out_onnx_path: &Path,
    cfg: &RerankerTrainConfig,
) -> Result<RerankerTrainReport> {
    let t0 = Instant::now();
    let db = KuralDb::open_with_models_dir(db_path, models_dir)
        .with_context(|| format!("opening KuralDb {}", db_path.display()))?;
    if !db.embeddings_loaded() {
        bail!("KuralDb embeddings must be loaded to train Stage-2 reranker");
    }

    let train_pairs = read_pairs_stratified(
        &artifacts_dir.join("train_pairs.jsonl"),
        cfg.max_train_slates,
        cfg.seed,
    )?;
    let val_pairs = read_pairs_stratified(
        &artifacts_dir.join("val_pairs.jsonl"),
        cfg.max_val_slates,
        cfg.seed + 1,
    )?;

    let cache = RerankCorpusCache::build(&db)?;
    let (train_slates, _, _) = collect_slates(&db, &cache, &train_pairs, cfg.top_k)?;
    let (val_slates, val_stage1_r1, val_stage1_mrr10) =
        collect_slates(&db, &cache, &val_pairs, cfg.top_k)?;
    if train_slates.is_empty() || val_slates.is_empty() {
        bail!(
            "insufficient Stage-1 slates (train={}, val={})",
            train_slates.len(),
            val_slates.len()
        );
    }

    let mlp = MlpVars::new(RERANKER_FEATURE_DIM, cfg.hidden1, cfg.hidden2, cfg.seed)?;
    let mut optimizer = AdamW::new(
        mlp.all_vars(),
        ParamsAdamW {
            lr: cfg.lr,
            weight_decay: 1e-4,
            ..Default::default()
        },
    )?;

    let mut rng = StdRng::seed_from_u64(cfg.seed + 7);
    let mut indices: Vec<usize> = (0..train_slates.len()).collect();
    let mut best_score = -1.0_f64;
    let mut best_spec = mlp.to_onnx_spec()?;
    let mut best_metrics = (0.0_f64, 0.0_f64, 0.0_f64);

    for epoch in 1..=cfg.epochs {
        indices.shuffle(&mut rng);
        let use_ste = epoch >= cfg.epochs / 2;

        for chunk in indices.chunks(cfg.batch_slates) {
            let mut slate_losses = Vec::with_capacity(chunk.len());
            for &idx in chunk {
                let s = &train_slates[idx];
                let x = Tensor::from_slice(
                    &s.features,
                    (s.slate_len, RERANKER_FEATURE_DIM),
                    &Device::Cpu,
                )?;
                let logits = mlp.forward_logits(&x, use_ste)?.squeeze(1)?; // [K]

                // Listwise softmax CE over the Stage-1 slate
                let lp = log_softmax(&logits.unsqueeze(0)?, 1)?.squeeze(0)?;
                let target_t = Tensor::new(vec![s.target_pos as u32], &Device::Cpu)?;
                let ce_loss = lp.index_select(&target_t, 0)?.squeeze(0)?.neg()?;

                // Calibrated binary CE loss on sigmoid(logits)
                let probs = candle_nn::ops::sigmoid(&logits)?;
                let mut labels_vec = vec![0.0_f32; s.slate_len];
                labels_vec[s.target_pos] = 1.0_f32;
                let labels = Tensor::from_vec(labels_vec, (s.slate_len,), &Device::Cpu)?;
                let mut weights_vec =
                    vec![1.0_f32 / ((s.slate_len - 1).max(1) as f32); s.slate_len];
                weights_vec[s.target_pos] = 1.0_f32;
                let w_bce = Tensor::from_vec(weights_vec, (s.slate_len,), &Device::Cpu)?;

                let p_clamped = probs.clamp(1e-5_f32, 1.0 - 1e-5_f32)?;
                let pos_bce = (&labels * p_clamped.log()?)?;
                let neg_bce = ((1.0_f64 - &labels)? * (1.0_f64 - &p_clamped)?.log()?)?;
                let bce_loss = ((pos_bce + neg_bce)?.neg()? * w_bce)?.mean_all()?;

                // Pairwise rank margin on positive prob vs strongest distractor prob
                let p_pos = probs.index_select(&target_t, 0)?.squeeze(0)?;
                let mut neg_mask = vec![0.0_f32; s.slate_len];
                neg_mask[s.target_pos] = -2.0_f32;
                let max_neg_p = (&probs
                    + &Tensor::from_vec(neg_mask, (s.slate_len,), &Device::Cpu)?)?
                    .max(0)?;
                let margin_loss = (0.35_f64 - (&p_pos - &max_neg_p)?)?.relu()?;

                slate_losses.push((ce_loss + (bce_loss * 0.5_f64)? + (margin_loss * 0.75_f64)?)?);
            }
            let batch_loss = Tensor::stack(&slate_losses, 0)?.mean_all()?;
            let grads = batch_loss.backward()?;
            let cos_p = (epoch as f64) / (cfg.epochs as f64);
            let cur_lr =
                cfg.lr * 0.1 + 0.5 * cfg.lr * 0.9 * (1.0 + (std::f64::consts::PI * cos_p).cos());
            optimizer.set_learning_rate(cur_lr);
            optimizer.step(&grads)?;
        }

        if epoch % 4 == 0 || epoch == cfg.epochs {
            let candidate_spec = mlp.to_onnx_spec()?;
            let (vr1, vr3, vmrr) =
                eval_spec_int8_on_slates(&candidate_spec, &val_slates, cfg.blend_alpha)?;
            let sel = 0.60 * vr1 + 0.40 * vmrr;
            if sel > best_score {
                best_score = sel;
                best_spec = candidate_spec;
                best_metrics = (vr1, vr3, vmrr);
            }
        }
    }

    let sample_slate = &val_slates[0];
    let parity_diff = export_and_verify_mlp_int8_onnx(
        &best_spec,
        out_onnx_path,
        &sample_slate.features,
        sample_slate.slate_len,
    )?;

    Ok(RerankerTrainReport {
        train_slates: train_slates.len(),
        val_slates: val_slates.len(),
        val_stage1_r1,
        val_stage1_mrr10,
        val_reranked_int8_r1: best_metrics.0,
        val_reranked_int8_r3: best_metrics.1,
        val_reranked_int8_mrr10: best_metrics.2,
        onnx_parity_max_diff: parity_diff,
        out_onnx_path: out_onnx_path.display().to_string(),
        elapsed_sec: (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
    })
}
