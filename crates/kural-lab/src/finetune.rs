//! Pure-Rust Candle CPU contrastive fine-tuning + INT8 STE QAT trainer for `model2vec`.

use crate::corpus::{
    ContrastivePair, OosNegative, load_i8_embeddings_matrix, load_tokenizer_and_unk,
};
use anyhow::{Result, bail};
use candle_core::{D, DType, Device, Tensor, Var};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, ops::log_softmax};
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Debug, Clone)]
pub struct FinetuneConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub temperature: f32,
    pub anchor_weight: f32,
    pub oos_weight: f32,
    pub margin_weight: f32,
    pub seed: u64,
}

impl Default for FinetuneConfig {
    fn default() -> Self {
        Self {
            epochs: 9,
            batch_size: 192,
            lr: 0.16,
            temperature: 0.05,
            anchor_weight: 0.0055,
            oos_weight: 5.8,
            margin_weight: 1.45,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalMetrics {
    pub val_r1: f64,
    pub val_r3: f64,
    pub val_r15: f64,
    pub val_mrr10: f64,
    pub val_pos_cos: f64,
    pub oos_max_cos_mean: f64,
    pub selection_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpochRecord {
    pub epoch: usize,
    pub use_ste: bool,
    pub train_loss: f64,
    pub val_r1: f64,
    pub val_r3: f64,
    pub val_r15: f64,
    pub val_mrr10: f64,
    pub val_pos_cos: f64,
    pub oos_max_cos_mean: f64,
    pub selection_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingReport {
    pub baseline: RetrievalMetrics,
    pub best_val: RetrievalMetrics,
    pub history: Vec<EpochRecord>,
    pub out_emb_dir: String,
    pub elapsed_sec: f64,
}

pub fn modality_weight(modality: &str) -> f32 {
    if modality.starts_with("tanglish") {
        1.65
    } else if modality.starts_with("english") {
        1.35
    } else if modality.starts_with("stt_") {
        1.25
    } else {
        1.10
    }
}

fn ste_quantize_i8(w: &Tensor) -> candle_core::Result<Tensor> {
    let clamped = w.clamp(-127.0_f32, 127.0_f32)?;
    let rounded = clamped.round()?;
    let delta = rounded.sub(w)?.detach();
    w.add(&delta)
}

fn tokenize_texts(texts: &[String], tok: &Tokenizer, unk_id: Option<u32>) -> Result<Vec<Vec<u32>>> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let inputs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let encs = tok
        .encode_batch(inputs, false)
        .map_err(|e| anyhow::anyhow!("tokenizer encode_batch failed: {e}"))?;
    Ok(encs
        .into_iter()
        .map(|enc| {
            enc.get_ids()
                .iter()
                .copied()
                .filter(|id| unk_id != Some(*id))
                .collect()
        })
        .collect())
}

struct BagTensors {
    flat_ids: Tensor,
    bag_indices: Tensor,
    inv_counts: Tensor,
    num_bags: usize,
}

fn build_bag_tensors(
    token_lists: &[Vec<u32>],
    id_to_active: &HashMap<u32, u32>,
) -> Result<BagTensors> {
    let num_bags = token_lists.len();
    let mut flat = Vec::new();
    let mut bag_idx = Vec::new();
    let mut inv_counts = Vec::with_capacity(num_bags);

    for (b, ids) in token_lists.iter().enumerate() {
        let mut mapped: Vec<u32> = ids
            .iter()
            .filter_map(|t| id_to_active.get(t).copied())
            .collect();
        if mapped.is_empty() {
            mapped.push(0);
        }
        inv_counts.push(1.0_f32 / (mapped.len() as f32));
        for m in mapped {
            flat.push(m);
            bag_idx.push(b as u32);
        }
    }

    let flat_len = flat.len();
    Ok(BagTensors {
        flat_ids: Tensor::from_vec(flat, (flat_len,), &Device::Cpu)?,
        bag_indices: Tensor::from_vec(bag_idx, (flat_len,), &Device::Cpu)?,
        inv_counts: Tensor::from_vec(inv_counts, (num_bags, 1), &Device::Cpu)?,
        num_bags,
    })
}

fn pool_norm(
    weight: &Tensor,
    bags: &BagTensors,
    dim: usize,
    use_ste: bool,
) -> candle_core::Result<Tensor> {
    let w_eff = if use_ste {
        ste_quantize_i8(weight)?
    } else {
        weight.clamp(-127.0_f32, 127.0_f32)?
    };
    let gathered = w_eff.index_select(&bags.flat_ids, 0)?;
    let zeros = Tensor::zeros((bags.num_bags, dim), DType::F32, &Device::Cpu)?;
    let summed = zeros.index_add(&bags.bag_indices, &gathered, 0)?;
    let mean = summed.broadcast_mul(&bags.inv_counts)?;
    let sq_sum = mean.sqr()?.sum_keepdim(D::Minus1)?;
    let norm = (sq_sum + 1e-12_f64)?.sqrt()?;
    mean.broadcast_div(&norm)
}

pub fn evaluate_int8_retrieval(
    w_full_f32: &[f32],
    dim: usize,
    doc_toks: &[Vec<u32>],
    val_toks: &[Vec<u32>],
    val_items: &[ContrastivePair],
    oos_toks: &[Vec<u32>],
) -> RetrievalMetrics {
    let w_q: Vec<f32> = w_full_f32
        .iter()
        .map(|&v| f32::from(v.round().clamp(-127.0, 127.0) as i8))
        .collect();

    let encode_toks = |t_lists: &[Vec<u32>]| -> Vec<f32> {
        let mut out = vec![0.0_f32; t_lists.len() * dim];
        for (i, ids) in t_lists.iter().enumerate() {
            if ids.is_empty() {
                continue;
            }
            let row = &mut out[i * dim..(i + 1) * dim];
            let mut cnt = 0usize;
            for &tid in ids {
                let start = (tid as usize) * dim;
                if start + dim <= w_q.len() {
                    for d in 0..dim {
                        row[d] += w_q[start + d];
                    }
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let inv = 1.0 / (cnt as f32);
                let mut sq = 0.0_f32;
                for v in row.iter_mut() {
                    *v *= inv;
                    sq += *v * *v;
                }
                let n = sq.sqrt();
                if n > 1e-12 {
                    let inv_n = 1.0 / n;
                    for v in row.iter_mut() {
                        *v *= inv_n;
                    }
                }
            }
        }
        out
    };

    let doc_vecs = encode_toks(doc_toks);
    let val_vecs = encode_toks(val_toks);
    let oos_vecs = encode_toks(oos_toks);
    let n_docs = doc_toks.len();

    let mut r1 = 0.0_f64;
    let mut r3 = 0.0_f64;
    let mut r15 = 0.0_f64;
    let mut mrr10 = 0.0_f64;
    let mut pos_cos_sum = 0.0_f64;

    for (i, item) in val_items.iter().enumerate() {
        let qv = &val_vecs[i * dim..(i + 1) * dim];
        let target = (item.kural_number as usize).saturating_sub(1);
        let mut sims: Vec<(usize, f32)> = (0..n_docs)
            .map(|d| {
                let dv = &doc_vecs[d * dim..(d + 1) * dim];
                let dot: f32 = qv.iter().zip(dv.iter()).map(|(&a, &b)| a * b).sum();
                (d, dot)
            })
            .collect();
        if target < sims.len() {
            pos_cos_sum += f64::from(sims[target].1);
        }
        sims.sort_by(|a, b| b.1.total_cmp(&a.1));
        if sims.first().is_some_and(|&(d, _)| d == target) {
            r1 += 1.0;
        }
        if sims.iter().take(3).any(|&(d, _)| d == target) {
            r3 += 1.0;
        }
        if sims.iter().take(15).any(|&(d, _)| d == target) {
            r15 += 1.0;
        }
        if let Some(pos) = sims.iter().take(10).position(|&(d, _)| d == target) {
            mrr10 += 1.0 / ((pos + 1) as f64);
        }
    }

    let n_val = val_items.len().max(1) as f64;
    let mut oos_max_sum = 0.0_f64;
    if !oos_toks.is_empty() {
        for i in 0..oos_toks.len() {
            let ov = &oos_vecs[i * dim..(i + 1) * dim];
            let mut max_sim = f32::NEG_INFINITY;
            for d in 0..n_docs {
                let dv = &doc_vecs[d * dim..(d + 1) * dim];
                let dot: f32 = ov.iter().zip(dv.iter()).map(|(&a, &b)| a * b).sum();
                if dot > max_sim {
                    max_sim = dot;
                }
            }
            if max_sim.is_finite() {
                oos_max_sum += f64::from(max_sim);
            }
        }
        oos_max_sum /= oos_toks.len() as f64;
    }

    let val_r1 = r1 / n_val;
    let val_r3 = r3 / n_val;
    let val_r15 = r15 / n_val;
    let val_mrr10 = mrr10 / n_val;
    let selection_score =
        0.40 * val_r1 + 0.35 * val_mrr10 + 0.25 * val_r15 - 0.15 * (oos_max_sum - 0.24).max(0.0);

    RetrievalMetrics {
        val_r1,
        val_r3,
        val_r15,
        val_mrr10,
        val_pos_cos: pos_cos_sum / n_val,
        oos_max_cos_mean: oos_max_sum,
        selection_score,
    }
}

fn read_jsonl<T: serde::de::DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let raw = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            out.push(serde_json::from_str(trimmed)?);
        }
    }
    Ok(out)
}

/// Contrastively fine-tune `model2vec` static INT8 embeddings on CPU via Candle + STE QAT.
pub fn train_and_export(
    base_emb_dir: &Path,
    artifacts_dir: &Path,
    out_emb_dir: &Path,
    cfg: &FinetuneConfig,
) -> Result<TrainingReport> {
    let t_start = Instant::now();
    let (tok, unk_id) = load_tokenizer_and_unk(base_emb_dir)?;
    let (w0_i8, vocab_rows, dim) = load_i8_embeddings_matrix(base_emb_dir)?;
    let w0_f32: Vec<f32> = w0_i8.iter().map(|&v| f32::from(v)).collect();

    let doc_map_raw = std::fs::read_to_string(artifacts_dir.join("doc_texts.json"))?;
    let doc_map: BTreeMap<String, String> = serde_json::from_str(&doc_map_raw)?;
    let doc_texts: Vec<String> = (1..=1330)
        .map(|n| doc_map.get(&n.to_string()).cloned().unwrap_or_default())
        .collect();

    let kb_path = artifacts_dir.join("kb_texts.json");
    let kb_texts: Vec<String> = if kb_path.is_file() {
        let kb_map: BTreeMap<String, String> =
            serde_json::from_str(&std::fs::read_to_string(&kb_path)?)?;
        kb_map.into_values().collect()
    } else {
        Vec::new()
    };

    let train_items: Vec<ContrastivePair> = read_jsonl(&artifacts_dir.join("train_pairs.jsonl"))?;
    let val_items: Vec<ContrastivePair> = read_jsonl(&artifacts_dir.join("val_pairs.jsonl"))?;
    let oos_items: Vec<OosNegative> = read_jsonl(&artifacts_dir.join("oos_negatives.jsonl"))?;
    let oos_texts: Vec<String> = oos_items.into_iter().map(|x| x.text).collect();

    let doc_toks = tokenize_texts(&doc_texts, &tok, unk_id)?;
    let kb_toks = tokenize_texts(&kb_texts, &tok, unk_id)?;
    let train_queries: Vec<String> = train_items.iter().map(|x| x.query.clone()).collect();
    let train_toks_all = tokenize_texts(&train_queries, &tok, unk_id)?;
    let val_queries: Vec<String> = val_items.iter().map(|x| x.query.clone()).collect();
    let val_toks = tokenize_texts(&val_queries, &tok, unk_id)?;
    let oos_toks_all = tokenize_texts(&oos_texts, &tok, unk_id)?;

    let valid_train: Vec<(ContrastivePair, Vec<u32>)> = train_items
        .into_iter()
        .zip(train_toks_all)
        .filter(|(_, toks)| !toks.is_empty())
        .collect();
    if valid_train.is_empty() {
        bail!(
            "no non-empty training pairs found in {}",
            artifacts_dir.display()
        );
    }
    let oos_toks: Vec<Vec<u32>> = oos_toks_all.into_iter().filter(|t| !t.is_empty()).collect();

    let mut active_set: HashSet<u32> = HashSet::new();
    active_set.insert(0);
    for ids in doc_toks.iter().chain(kb_toks.iter()).chain(oos_toks.iter()) {
        active_set.extend(ids.iter().copied());
    }
    for (_, ids) in &valid_train {
        active_set.extend(ids.iter().copied());
    }
    let mut active_ids: Vec<u32> = active_set.into_iter().collect();
    active_ids.sort_unstable();
    let id_to_active: HashMap<u32, u32> = active_ids
        .iter()
        .enumerate()
        .map(|(idx, &raw)| (raw, idx as u32))
        .collect();

    let mut doc_token_set: HashSet<u32> = HashSet::new();
    for ids in doc_toks.iter().chain(kb_toks.iter()) {
        doc_token_set.extend(ids.iter().copied());
    }
    let anchor_scale_data: Vec<f32> = active_ids
        .iter()
        .map(|id| {
            if doc_token_set.contains(id) {
                1.0
            } else {
                0.12
            }
        })
        .collect();
    let anchor_scale_vec =
        Tensor::from_vec(anchor_scale_data, (active_ids.len(), 1), &Device::Cpu)?;

    let doc_bags = build_bag_tensors(&doc_toks, &id_to_active)?;
    let kb_bags = if !kb_toks.is_empty() {
        Some(build_bag_tensors(&kb_toks, &id_to_active)?)
    } else {
        None
    };

    let baseline_metrics =
        evaluate_int8_retrieval(&w0_f32, dim, &doc_toks, &val_toks, &val_items, &oos_toks);

    let mut w_init_active = Vec::with_capacity(active_ids.len() * dim);
    for &raw_id in &active_ids {
        let start = (raw_id as usize) * dim;
        w_init_active.extend_from_slice(&w0_f32[start..start + dim]);
    }
    let w_anchor = Tensor::from_vec(w_init_active.clone(), (active_ids.len(), dim), &Device::Cpu)?;
    let weight_var = Var::from_vec(w_init_active.clone(), (active_ids.len(), dim), &Device::Cpu)?;

    let mut optimizer = AdamW::new(
        vec![weight_var.clone()],
        ParamsAdamW {
            lr: cfg.lr,
            weight_decay: 0.0,
            ..Default::default()
        },
    )?;

    let steps_per_epoch = valid_train.len().div_ceil(cfg.batch_size).max(1);
    let total_steps = (cfg.epochs * steps_per_epoch).max(1) as f64;
    let min_lr = cfg.lr * 0.08;
    let scale = 1.0_f64 / f64::from(cfg.temperature.max(1e-4));

    let mut best_score = baseline_metrics.selection_score;
    let mut best_active = w_init_active;
    let mut best_metrics = baseline_metrics.clone();
    let mut history = Vec::with_capacity(cfg.epochs);

    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut indices: Vec<usize> = (0..valid_train.len()).collect();
    let mut global_step = 0usize;

    for epoch in 1..=cfg.epochs {
        indices.shuffle(&mut rng);
        let use_ste = epoch >= (cfg.epochs / 2).max(2);
        let mut ep_loss = 0.0_f64;
        let mut n_batches = 0usize;

        for chunk in indices.chunks(cfg.batch_size) {
            let b_len = chunk.len();
            let b_toks: Vec<Vec<u32>> = chunk.iter().map(|&i| valid_train[i].1.clone()).collect();
            let q_bags = build_bag_tensors(&b_toks, &id_to_active)?;

            let target_vec: Vec<u32> = chunk
                .iter()
                .map(|&i| (valid_train[i].0.kural_number as u32).saturating_sub(1))
                .collect();
            let targets = Tensor::from_vec(target_vec.clone(), (b_len,), &Device::Cpu)?;

            let sw_vec: Vec<f32> = chunk
                .iter()
                .map(|&i| modality_weight(&valid_train[i].0.modality))
                .collect();
            let sample_w = Tensor::from_vec(sw_vec, (b_len,), &Device::Cpu)?;

            let mut hn_flat = Vec::with_capacity(b_len * 6);
            for &i in chunk {
                let target_0 = (valid_train[i].0.kural_number as u32).saturating_sub(1);
                let mut hn: Vec<u32> = valid_train[i]
                    .0
                    .hard_negatives
                    .iter()
                    .map(|&n| (n as u32).saturating_sub(1))
                    .filter(|&n| n != target_0)
                    .collect();
                while hn.len() < 6 {
                    let cand = rng.random_range(0..1330u32);
                    if cand != target_0 {
                        hn.push(cand);
                    }
                }
                hn_flat.extend_from_slice(&hn[..6]);
            }
            let hard_negs = Tensor::from_vec(hn_flat, (b_len, 6), &Device::Cpu)?;

            let d_emb = pool_norm(weight_var.as_tensor(), &doc_bags, dim, use_ste)?;
            let q_emb = pool_norm(weight_var.as_tensor(), &q_bags, dim, use_ste)?;

            let sim_mat = q_emb.matmul(&d_emb.t()?)?;
            let logits = (&sim_mat * scale)?;
            let log_probs = log_softmax(&logits, 1)?;
            let target_lp = log_probs.gather(&targets.unsqueeze(1)?, 1)?.squeeze(1)?;
            let smooth_mean = log_probs.mean(1)?;
            let ce_per = ((target_lp * -0.98)? + (smooth_mean * -0.02)?)?;
            let loss_nce = (ce_per * &sample_w)?.mean_all()?;

            // Positive cosine floor + hard negative & global max margin
            let pos_cos = sim_mat.gather(&targets.unsqueeze(1)?, 1)?.squeeze(1)?;
            let hard_neg_cos = sim_mat.gather(&hard_negs, 1)?;

            let mut mask_vec = vec![0.0_f32; b_len * 1330];
            for (r, &t) in target_vec.iter().enumerate() {
                if (t as usize) < 1330 {
                    mask_vec[r * 1330 + (t as usize)] = -2.0;
                }
            }
            let target_mask = Tensor::from_vec(mask_vec, (b_len, 1330), &Device::Cpu)?;
            let max_other_cos = (&sim_mat + &target_mask)?.max(1)?;

            let loss_floor = ((0.71_f64 - &pos_cos)?.relu()?.sqr()?).mean_all()?;
            let margin_global = (0.24_f64 - (&pos_cos - &max_other_cos)?)?
                .relu()?
                .mean_all()?;
            let margin_hard = (0.28_f64 - pos_cos.unsqueeze(1)?.broadcast_sub(&hard_neg_cos)?)?
                .relu()?
                .mean_all()?;
            let loss_margin = (margin_global + (margin_hard * 0.75)?)?;

            // OOS separation hinge
            let loss_oos = if !oos_toks.is_empty() {
                let sample_n = oos_toks.len().min(96);
                let mut o_sample = Vec::with_capacity(sample_n);
                for _ in 0..sample_n {
                    o_sample.push(oos_toks[rng.random_range(0..oos_toks.len())].clone());
                }
                let o_bags = build_bag_tensors(&o_sample, &id_to_active)?;
                let o_emb = pool_norm(weight_var.as_tensor(), &o_bags, dim, use_ste)?;
                let ref_emb = if let Some(ref kbb) = kb_bags {
                    let kb_emb = pool_norm(weight_var.as_tensor(), kbb, dim, use_ste)?;
                    Tensor::cat(&[&d_emb, &kb_emb], 0)?
                } else {
                    d_emb.clone()
                };
                let o_sims = o_emb.matmul(&ref_emb.t()?)?;
                let (_, sorted_idx) = o_sims.detach().sort_last_dim(false)?;
                let k_top = 20usize.min(o_sims.dim(1)?);
                let top_idx = sorted_idx.narrow(1, 0, k_top)?;
                let o_top = o_sims.gather(&top_idx, 1)?;
                ((o_top - 0.14_f64)?.relu()?.sqr()?).mean_all()?
            } else {
                Tensor::new(0.0_f32, &Device::Cpu)?
            };

            let diff_anchor = weight_var.as_tensor().sub(&w_anchor)?;
            let loss_anchor = diff_anchor
                .sqr()?
                .broadcast_mul(&anchor_scale_vec)?
                .mean_all()?;
            let row_norms = (weight_var.as_tensor().sqr()?.sum(1)? + 1e-12_f64)?.sqrt()?;
            let loss_norm_cap = ((row_norms - 135.0_f64)?.relu()?.sqr()?).mean_all()?;

            let total_loss = (loss_nce
                + (loss_margin * f64::from(cfg.margin_weight))?
                + (loss_floor * 0.75_f64)?
                + (loss_oos * f64::from(cfg.oos_weight))?
                + (loss_anchor * f64::from(cfg.anchor_weight))?
                + (loss_norm_cap * 0.02_f64)?)?;

            let mut grads = total_loss.backward()?;
            if let Some(g) = grads.remove(weight_var.as_tensor()) {
                let g_norm = g.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
                let clipped = if g_norm > 5.0 {
                    (g * (5.0_f64 / f64::from(g_norm)))?
                } else {
                    g
                };
                grads.insert(weight_var.as_tensor(), clipped);
            }

            let cos_progress = ((global_step as f64) / total_steps).min(1.0);
            let cur_lr = min_lr
                + 0.5 * (cfg.lr - min_lr) * (1.0 + (std::f64::consts::PI * cos_progress).cos());
            optimizer.set_learning_rate(cur_lr);
            optimizer.step(&grads)?;

            let clamped = weight_var.as_tensor().clamp(-127.0_f32, 127.0_f32)?;
            weight_var.set(&clamped)?;

            ep_loss += f64::from(total_loss.to_scalar::<f32>()?);
            n_batches += 1;
            global_step += 1;
        }

        let curr_active: Vec<f32> = weight_var.as_tensor().flatten_all()?.to_vec1()?;
        let mut w_curr_full = w0_f32.clone();
        for (a_idx, &raw_id) in active_ids.iter().enumerate() {
            let dst = (raw_id as usize) * dim;
            let src = a_idx * dim;
            w_curr_full[dst..dst + dim].copy_from_slice(&curr_active[src..src + dim]);
        }
        let val_metrics = evaluate_int8_retrieval(
            &w_curr_full,
            dim,
            &doc_toks,
            &val_toks,
            &val_items,
            &oos_toks,
        );

        history.push(EpochRecord {
            epoch,
            use_ste,
            train_loss: ep_loss / n_batches.max(1) as f64,
            val_r1: val_metrics.val_r1,
            val_r3: val_metrics.val_r3,
            val_r15: val_metrics.val_r15,
            val_mrr10: val_metrics.val_mrr10,
            val_pos_cos: val_metrics.val_pos_cos,
            oos_max_cos_mean: val_metrics.oos_max_cos_mean,
            selection_score: val_metrics.selection_score,
        });

        if val_metrics.selection_score > best_score {
            best_score = val_metrics.selection_score;
            best_active = curr_active;
            best_metrics = val_metrics;
        }
    }

    // Export INT8 `model.safetensors` alongside `config.json` and `tokenizer.json`
    std::fs::create_dir_all(out_emb_dir)?;
    let mut w_final = w0_f32;
    for (a_idx, &raw_id) in active_ids.iter().enumerate() {
        let dst = (raw_id as usize) * dim;
        let src = a_idx * dim;
        w_final[dst..dst + dim].copy_from_slice(&best_active[src..src + dim]);
    }
    let w_final_bytes: Vec<u8> = w_final
        .iter()
        .map(|&v| (v.round().clamp(-127.0, 127.0) as i8) as u8)
        .collect();
    let tv = TensorView::new(StDtype::I8, vec![vocab_rows, dim], &w_final_bytes)?;
    let mut tensors = BTreeMap::new();
    tensors.insert("embeddings".to_string(), tv);
    safetensors::serialize_to_file(&tensors, &None, &out_emb_dir.join("model.safetensors"))?;

    if base_emb_dir != out_emb_dir {
        std::fs::copy(
            base_emb_dir.join("config.json"),
            out_emb_dir.join("config.json"),
        )?;
        std::fs::copy(
            base_emb_dir.join("tokenizer.json"),
            out_emb_dir.join("tokenizer.json"),
        )?;
    }

    let report = TrainingReport {
        baseline: baseline_metrics,
        best_val: best_metrics,
        history,
        out_emb_dir: out_emb_dir.display().to_string(),
        elapsed_sec: (t_start.elapsed().as_secs_f64() * 100.0).round() / 100.0,
    };
    std::fs::write(
        artifacts_dir.join("training_report.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candle_ste_quantize_and_bag_pool_backward_propagate_cleanly() {
        let weight = Var::from_vec(
            vec![10.4_f32, -20.2, 5.7, 30.1, -10.8, 12.2],
            (3, 2),
            &Device::Cpu,
        )
        .unwrap();
        let bags = BagTensors {
            flat_ids: Tensor::from_vec(vec![0u32, 1u32, 2u32], (3,), &Device::Cpu).unwrap(),
            bag_indices: Tensor::from_vec(vec![0u32, 0u32, 1u32], (3,), &Device::Cpu).unwrap(),
            inv_counts: Tensor::from_vec(vec![0.5_f32, 1.0_f32], (2, 1), &Device::Cpu).unwrap(),
            num_bags: 2,
        };
        let emb = pool_norm(weight.as_tensor(), &bags, 2, true).unwrap();
        let sim = emb
            .narrow(0, 0, 1)
            .unwrap()
            .matmul(&emb.narrow(0, 1, 1).unwrap().t().unwrap())
            .unwrap();
        let loss = (1.0_f64 - sim).unwrap().mean_all().unwrap();
        let grads = loss.backward().unwrap();
        let g = grads
            .get(weight.as_tensor())
            .expect("gradient present through STE + index_add");
        let g_norm: f32 = g.sqr().unwrap().sum_all().unwrap().to_scalar().unwrap();
        assert!(g_norm.is_finite() && g_norm > 0.0);
    }
}
