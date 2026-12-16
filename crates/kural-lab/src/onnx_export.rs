//! Pure-Rust ONNX protobuf exporter (`DequantizeLinear -> MatMul -> Add -> Relu -> ... -> Sigmoid`)
//! with per-output-channel symmetric INT8 weight quantization and `tract-onnx` parity verification.

use anyhow::{Context, Result, bail};
use prost::Message;
use std::io::Cursor;
use std::path::Path;
use tract_onnx::pb::attribute_proto::AttributeType;
use tract_onnx::pb::tensor_proto::DataType;
use tract_onnx::pb::tensor_shape_proto::Dimension;
use tract_onnx::pb::tensor_shape_proto::dimension::Value as DimValue;
use tract_onnx::pb::type_proto::{Tensor as TypeTensor, Value as TypeValue};
use tract_onnx::pb::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, StringStringEntryProto,
    TensorProto, TensorShapeProto, TypeProto, ValueInfoProto,
};
use tract_onnx::prelude::*;

/// Quantized linear layer specification `[in_dim, out_dim]` in row-major `[row * out_dim + col]` order.
#[derive(Debug, Clone)]
pub struct FloatLinearLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major weights `[in_dim, out_dim]` (`w[i * out_dim + j]`).
    pub weights: Vec<f32>,
    /// Bias vector `[out_dim]`.
    pub bias: Vec<f32>,
}

/// Multi-layer perceptron exported with per-output-channel INT8 weights + `DequantizeLinear` ops.
#[derive(Debug, Clone)]
pub struct MlpOnnxSpec {
    pub in_dim: usize,
    pub layers: Vec<FloatLinearLayer>,
    pub apply_final_sigmoid: bool,
}

/// Quantize a `[in_dim, out_dim]` row-major matrix symmetrically per output column (`axis = 1`).
pub fn quantize_weights_per_col_i8(
    weights: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> Result<(Vec<i8>, Vec<f32>, Vec<i8>)> {
    if weights.len() != in_dim * out_dim {
        bail!(
            "weight len {} does not match {in_dim}x{out_dim}",
            weights.len()
        );
    }
    let mut scales = vec![0.0_f32; out_dim];
    for j in 0..out_dim {
        let mut max_abs = 0.0_f32;
        for i in 0..in_dim {
            max_abs = max_abs.max(weights[i * out_dim + j].abs());
        }
        scales[j] = if max_abs > 1e-12 && max_abs.is_finite() {
            max_abs / 127.0
        } else {
            1.0 / 127.0
        };
    }

    let mut q = vec![0i8; weights.len()];
    for i in 0..in_dim {
        for j in 0..out_dim {
            let scaled = (weights[i * out_dim + j] / scales[j])
                .round()
                .clamp(-127.0, 127.0);
            q[i * out_dim + j] = scaled as i8;
        }
    }
    let zp = vec![0i8; out_dim];
    Ok((q, scales, zp))
}

/// Encode [`MlpOnnxSpec`] into ONNX ModelProto bytes with `DequantizeLinear (axis=1) -> MatMul -> Add -> Relu`
/// and optional final `Sigmoid`, using dynamic symbolic batch dimension `"batch"`.
pub fn encode_mlp_int8_onnx(spec: &MlpOnnxSpec) -> Result<Vec<u8>> {
    if spec.layers.is_empty() {
        bail!("cannot export ONNX MLP with zero layers");
    }
    let mut expected_in = spec.in_dim;
    for (idx, layer) in spec.layers.iter().enumerate() {
        if layer.in_dim != expected_in {
            bail!(
                "layer {idx} expects in_dim={}, got {}",
                expected_in,
                layer.in_dim
            );
        }
        if layer.bias.len() != layer.out_dim {
            bail!(
                "layer {idx} bias len {} != out_dim {}",
                layer.bias.len(),
                layer.out_dim
            );
        }
        expected_in = layer.out_dim;
    }

    let final_out_dim = spec.layers.last().map(|l| l.out_dim).unwrap_or(1);
    let mut initializers = Vec::new();
    let mut nodes = Vec::new();
    let mut cur_act = "features".to_string();

    for (idx, layer) in spec.layers.iter().enumerate() {
        let (w_q, w_scales, w_zp) =
            quantize_weights_per_col_i8(&layer.weights, layer.in_dim, layer.out_dim)?;

        let wq_name = format!("l{idx}_w_q");
        let ws_name = format!("l{idx}_w_scale");
        let wzp_name = format!("l{idx}_w_zp");
        let wf_name = format!("l{idx}_w_f32");
        let b_name = format!("l{idx}_bias");
        let mm_name = format!("l{idx}_mm");
        let add_name = format!("l{idx}_add");

        initializers.push(tensor_i8(
            &wq_name,
            &[layer.in_dim as i64, layer.out_dim as i64],
            &w_q,
        ));
        initializers.push(tensor_f32(&ws_name, &[layer.out_dim as i64], &w_scales));
        initializers.push(tensor_i8(&wzp_name, &[layer.out_dim as i64], &w_zp));
        initializers.push(tensor_f32(&b_name, &[layer.out_dim as i64], &layer.bias));

        nodes.push(make_node(
            "DequantizeLinear",
            &[&wq_name, &ws_name, &wzp_name],
            &[&wf_name],
            vec![attr_int("axis", 1)],
        ));
        nodes.push(make_node(
            "MatMul",
            &[&cur_act, &wf_name],
            &[&mm_name],
            vec![],
        ));

        let is_last = idx + 1 == spec.layers.len();
        let out_name = if is_last && !spec.apply_final_sigmoid {
            "scores".to_string()
        } else {
            add_name.clone()
        };
        nodes.push(make_node("Add", &[&mm_name, &b_name], &[&out_name], vec![]));

        if !is_last {
            let relu_out = format!("l{idx}_relu");
            nodes.push(make_node("Relu", &[&out_name], &[&relu_out], vec![]));
            cur_act = relu_out;
        } else if spec.apply_final_sigmoid {
            nodes.push(make_node("Sigmoid", &[&out_name], &["scores"], vec![]));
            cur_act = "scores".to_string();
        } else {
            cur_act = out_name;
        }
    }

    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        producer_name: "kural-lab".to_string(),
        producer_version: env!("CARGO_PKG_VERSION").to_string(),
        model_version: 1,
        doc_string: "Thiruvalluvar AI Pure-Rust INT8 Stage-2 Reranker".to_string(),
        metadata_props: vec![StringStringEntryProto {
            key: "quantization".to_string(),
            value: "per_axis_int8_dequantize_linear".to_string(),
        }],
        graph: Some(GraphProto {
            name: "kural_stage2_reranker_int8".to_string(),
            input: vec![value_info_f32(
                "features",
                &[None, Some(spec.in_dim as i64)],
                Some("batch"),
            )],
            output: vec![value_info_f32(
                "scores",
                &[None, Some(final_out_dim as i64)],
                Some("batch"),
            )],
            initializer: initializers,
            node: nodes,
            ..Default::default()
        }),
        ..Default::default()
    };

    Ok(model.encode_to_vec())
}

/// Evaluate the float-precision MLP spec directly (reference parity check against INT8 ONNX).
pub fn eval_mlp_f32(spec: &MlpOnnxSpec, inputs: &[f32], batch: usize) -> Vec<f32> {
    let mut cur = inputs.to_vec();
    let mut cur_dim = spec.in_dim;
    for (idx, layer) in spec.layers.iter().enumerate() {
        let mut next = vec![0.0_f32; batch * layer.out_dim];
        let is_last = idx + 1 == spec.layers.len();
        for b in 0..batch {
            for j in 0..layer.out_dim {
                let mut acc = layer.bias[j];
                for i in 0..cur_dim {
                    acc += cur[b * cur_dim + i] * layer.weights[i * layer.out_dim + j];
                }
                if !is_last {
                    acc = acc.max(0.0);
                } else if spec.apply_final_sigmoid {
                    acc = 1.0 / (1.0 + (-acc).exp());
                }
                next[b * layer.out_dim + j] = acc;
            }
        }
        cur = next;
        cur_dim = layer.out_dim;
    }
    cur
}

/// Export [`MlpOnnxSpec`] to `out_path` and verify `tract-onnx` loads, optimizes, and runs
/// dynamic batch sizes (`batch = 1` and `batch = 15`) with tight INT8 quantization parity.
pub fn export_and_verify_mlp_int8_onnx(
    spec: &MlpOnnxSpec,
    out_path: &Path,
    sample_inputs: &[f32],
    sample_batch: usize,
) -> Result<f32> {
    let bytes = encode_mlp_int8_onnx(spec)?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    std::fs::write(out_path, &bytes)
        .with_context(|| format!("writing ONNX artifact {}", out_path.display()))?;

    let runnable = tract_onnx::onnx()
        .model_for_read(&mut Cursor::new(&bytes))
        .context("tract-onnx loading exported INT8 ONNX")?
        .into_optimized()
        .context("tract-onnx optimizing exported INT8 ONNX")?
        .into_runnable()
        .context("tract-onnx preparing runnable INT8 ONNX")?;

    // Check dynamic batch size N=1 as well as provided sample batch
    if sample_batch > 1 {
        let single = tract_onnx::prelude::tract_ndarray::Array2::from_shape_vec(
            (1, spec.in_dim),
            sample_inputs[..spec.in_dim].to_vec(),
        )?
        .into_tensor();
        let out_1 = runnable.run(tvec!(single.into()))?;
        let view_1 = out_1[0].to_plain_array_view::<f32>()?;
        if view_1.shape()[0] != 1 {
            bail!("expected batch=1 output row, got {:?}", view_1.shape());
        }
    }

    let tensor = tract_onnx::prelude::tract_ndarray::Array2::from_shape_vec(
        (sample_batch, spec.in_dim),
        sample_inputs.to_vec(),
    )?
    .into_tensor();
    let outputs = runnable.run(tvec!(tensor.into()))?;
    let out_view = outputs[0].to_plain_array_view::<f32>()?;
    let expected = eval_mlp_f32(spec, sample_inputs, sample_batch);

    let mut max_abs_diff = 0.0_f32;
    for (&got, &exp) in out_view.iter().zip(expected.iter()) {
        if !got.is_finite() {
            bail!("exported INT8 ONNX produced non-finite output {got}");
        }
        max_abs_diff = max_abs_diff.max((got - exp).abs());
    }
    Ok(max_abs_diff)
}

fn value_info_f32(name: &str, dims: &[Option<i64>], batch_sym: Option<&str>) -> ValueInfoProto {
    let shape_dims = dims
        .iter()
        .enumerate()
        .map(|(i, d)| Dimension {
            denotation: String::new(),
            value: Some(match d {
                Some(v) => DimValue::DimValue(*v),
                None => {
                    DimValue::DimParam(batch_sym.filter(|_| i == 0).unwrap_or("dim").to_string())
                }
            }),
        })
        .collect();
    ValueInfoProto {
        name: name.to_string(),
        r#type: Some(TypeProto {
            denotation: String::new(),
            value: Some(TypeValue::TensorType(TypeTensor {
                elem_type: DataType::Float as i32,
                shape: Some(TensorShapeProto { dim: shape_dims }),
            })),
        }),
        doc_string: String::new(),
    }
}

fn tensor_i8(name: &str, dims: &[i64], data: &[i8]) -> TensorProto {
    TensorProto {
        name: name.to_string(),
        dims: dims.to_vec(),
        data_type: DataType::Int8 as i32,
        raw_data: data.iter().map(|&v| v as u8).collect(),
        ..Default::default()
    }
}

fn tensor_f32(name: &str, dims: &[i64], data: &[f32]) -> TensorProto {
    let mut raw = Vec::with_capacity(data.len() * 4);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    TensorProto {
        name: name.to_string(),
        dims: dims.to_vec(),
        data_type: DataType::Float as i32,
        raw_data: raw,
        ..Default::default()
    }
}

fn make_node(
    op_type: &str,
    inputs: &[&str],
    outputs: &[&str],
    attrs: Vec<AttributeProto>,
) -> NodeProto {
    NodeProto {
        input: inputs.iter().map(|s| (*s).to_string()).collect(),
        output: outputs.iter().map(|s| (*s).to_string()).collect(),
        name: format!("{op_type}_{}", outputs.join("_")),
        op_type: op_type.to_string(),
        domain: String::new(),
        attribute: attrs,
        doc_string: String::new(),
    }
}

fn attr_int(name: &str, val: i64) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: AttributeType::Int as i32,
        i: val,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn export_and_verify_mlp_int8_onnx_preserves_f32_parity_across_batches() {
        let spec = MlpOnnxSpec {
            in_dim: 4,
            layers: vec![
                FloatLinearLayer {
                    in_dim: 4,
                    out_dim: 3,
                    weights: vec![
                        0.6, -0.2, 0.4, 0.1, 0.8, -0.5, -0.3, 0.4, 0.7, 0.5, -0.6, 0.2,
                    ],
                    bias: vec![0.05, -0.1, 0.02],
                },
                FloatLinearLayer {
                    in_dim: 3,
                    out_dim: 1,
                    weights: vec![1.1, -0.9, 0.6],
                    bias: vec![-0.05],
                },
            ],
            apply_final_sigmoid: true,
        };

        let mut inputs = Vec::with_capacity(15 * 4);
        for i in 0..15 {
            inputs.push(0.2 + (i as f32) * 0.03);
            inputs.push(-0.4 + (i as f32) * 0.02);
            inputs.push(0.5);
            inputs.push((i % 3) as f32 * 0.25);
        }

        let tmp = TempDir::new().expect("tempdir");
        let out_path = tmp.path().join("reranker/reranker_int8.onnx");
        let max_diff = export_and_verify_mlp_int8_onnx(&spec, &out_path, &inputs, 15)
            .expect("export and verify");
        assert!(
            max_diff < 0.02,
            "expected tight INT8 parity (< 0.02), got {max_diff}"
        );
        assert!(out_path.is_file());
    }
}
