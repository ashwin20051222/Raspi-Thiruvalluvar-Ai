#![forbid(unsafe_code)]
//! Pure-Rust offline evaluation, contrastive fine-tuning, INT8 reranker training,
//! ONNX export, and LangSmith trace synchronization lab (`kural-lab`).
//!
//! Host/developer-only workspace crate; excluded from runtime shipping packages.

pub mod corpus;
pub mod finetune;
pub mod golden;
pub mod langsmith;
pub mod onnx_export;
pub mod reranker_train;
pub mod translit;
