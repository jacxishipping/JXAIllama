//! Tests for `rci-model` slice 5: Llama model load, forward,
//! and session (prefill / generate).
//!
//! The real-model tests load
//! `models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf` (1.17 GB,
//! memory-mapped, never copied). They are skipped with a note
//! when the file is absent (it is gitignored and never
//! committed). Real-model forward passes are dispatched (AVX2
//! on this machine, M3 Slice 3) and slow (seconds per token),
//! so prompts are 1–3 tokens and generation is at most 3 tokens.
//!
//! The validation tests use synthetic `GgufFile` fixtures
//! (small, fast) and exercise
//! [`rci_model::validate_llama_model`] directly.

use std::path::PathBuf;

use rci_core::{EngineError, InferenceError};
use rci_gguf::{GgufFile, GgufType, MetadataKv, MetadataValue, TensorInfo};
#[cfg(target_arch = "x86_64")]
use rci_kernels::KernelOp;
use rci_model::{
    GenerationConfig, LlamaConfig, LlamaModel, ModelInfo, ModelMetadata, validate_llama_model,
};

// --- Real-model helpers ------------------------------------------------------

fn model_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("models")
        .join("tinyllama-1.1b-chat-v1.0.Q8_0.gguf")
}

/// Load the real model, or return `None` (after a note) when
/// the gitignored model file is absent.
fn load_real_model(config: LlamaConfig) -> Option<LlamaModel> {
    let path = model_path();
    if !path.exists() {
        eprintln!(
            "skipping real-model test: model file not found at {}",
            path.display()
        );
        return None;
    }
    Some(LlamaModel::load(&path, config).expect("real model must load"))
}

/// One-line summary of a logits vector, for `--nocapture` runs.
fn logits_summary(logits: &[f32]) -> String {
    let (mut argmax, mut max) = (0_usize, f32::NEG_INFINITY);
    let mut min = f32::INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > max {
            max = v;
            argmax = i;
        }
        if v < min {
            min = v;
        }
    }
    format!(
        "argmax={argmax} max={max:.4} min={min:.4} first5={:.4?}",
        &logits[..5]
    )
}

// --- Real-model tests --------------------------------------------------------

#[test]
fn load_real_model_dimensions_and_inventory() {
    let Some(model) = load_real_model(LlamaConfig::default()) else {
        return;
    };
    assert_eq!(model.hidden_size(), 2048);
    assert_eq!(model.num_layers(), 22);
    assert_eq!(model.feed_forward_length(), 5632);
    assert_eq!(model.attention_head_count(), 32);
    assert_eq!(model.kv_head_count(), 4);
    assert_eq!(model.head_dim(), 64);
    assert_eq!(model.vocab_size(), 32000);
    assert_eq!(model.context_length(), 2048);
    assert_eq!(model.max_seq_len(), 2048);
    assert_eq!(model.rms_eps(), 1e-5);
    assert_eq!(model.rope_theta(), 10_000.0);
    assert_eq!(model.bos_token_id(), Some(1));
    assert_eq!(model.eos_token_id(), Some(2));
    assert_eq!(model.info().tensor_count, 201);
    assert!(model.info().has_tensor("token_embd.weight"));
    assert!(model.info().has_tensor("output.weight"));
    assert!(model.info().has_tensor("output_norm.weight"));
    assert!(model.info().has_tensor("blk.21.ffn_down.weight"));
}

/// M3 Slice 3: the model detects the usable features once at
/// load and dispatches RMSNorm (and GEMV, via `rci-quant`)
/// through the registry. On this machine that must select the
/// AVX2 backends — this is the record of which kernels the
/// forward pass actually runs, not an inference from build
/// flags. The bitwise-determinism tests below still pass
/// unchanged: two sessions on the same machine take the same
/// dispatched path, so their logits agree exactly.
#[test]
#[cfg(target_arch = "x86_64")]
fn dispatch_report_selects_avx2_on_this_machine() {
    let Some(model) = load_real_model(LlamaConfig::default()) else {
        return;
    };
    let report = model.dispatch_report();
    eprintln!("{}", report.to_text());
    for (op, candidate) in [
        (KernelOp::RmsNorm, "rmsnorm-avx2"),
        (KernelOp::Gemv, "gemv-avx2"),
    ] {
        let selected = report
            .entries
            .iter()
            .find(|e| e.op == op && e.candidate == candidate)
            .unwrap_or_else(|| panic!("report has no {candidate} entry"));
        assert!(
            selected.eligible,
            "{candidate} must be selected on this machine: {:?}",
            selected.reason
        );
    }
}

#[test]
fn prefill_bos_finite_and_bitwise_deterministic() {
    let Some(model) = load_real_model(LlamaConfig::default()) else {
        return;
    };
    let mut first = model.create_session().unwrap();
    let result_a = first.prefill_tokens(&[1]).unwrap();
    assert_eq!(result_a.logits.len(), 32000);
    assert_eq!(result_a.tokens_processed, 1);
    assert!(result_a.logits.iter().all(|v| v.is_finite()));
    eprintln!("prefill [BOS=1]: {}", logits_summary(&result_a.logits));

    let mut second = model.create_session().unwrap();
    let result_b = second.prefill_tokens(&[1]).unwrap();
    assert_eq!(
        result_a.logits, result_b.logits,
        "prefill must be bitwise deterministic across fresh sessions"
    );
}

#[test]
fn prefill_short_sequence_finite() {
    let Some(model) = load_real_model(LlamaConfig::default()) else {
        return;
    };
    let mut session = model.create_session().unwrap();
    let result = session.prefill_tokens(&[1, 259, 13]).unwrap();
    assert_eq!(result.logits.len(), 32000);
    assert_eq!(result.tokens_processed, 3);
    assert_eq!(session.position(), 3);
    assert!(result.logits.iter().all(|v| v.is_finite()));
    eprintln!("prefill [1, 259, 13]: {}", logits_summary(&result.logits));
}

#[test]
fn greedy_generate_from_bos_returns_valid_ids() {
    let Some(model) = load_real_model(LlamaConfig::default()) else {
        return;
    };
    let mut session = model.create_session().unwrap();
    session.prefill_tokens(&[1]).unwrap();
    let generated = session
        .generate(GenerationConfig::with_max_new_tokens(3))
        .unwrap();
    assert!(generated.generated <= 3);
    assert_eq!(generated.generated, generated.tokens.len());
    assert!(generated.tokens.iter().all(|&t| t < 32000));
    eprintln!(
        "generate from [BOS], max 3: tokens={:?} stopped_on_eos={}",
        generated.tokens, generated.stopped_on_eos
    );
}

#[test]
fn reset_clears_position_and_cache_and_reproduces_logits() {
    let Some(model) = load_real_model(LlamaConfig::default()) else {
        return;
    };
    let mut session = model.create_session().unwrap();
    let first = session.prefill_tokens(&[1]).unwrap();
    assert_eq!(session.position(), 1);
    assert_eq!(session.cache_positions(0), 1);
    assert_eq!(session.cache_positions(21), 1);

    session.reset();
    assert_eq!(session.position(), 0);
    assert_eq!(session.cache_positions(0), 0);
    assert_eq!(session.cache_positions(21), 0);
    assert!(session.last_logits().is_none());

    let again = session.prefill_tokens(&[1]).unwrap();
    assert_eq!(
        again.logits, first.logits,
        "prefill after reset must reproduce the same logits"
    );
}

#[test]
fn empty_prompt_is_invalid_input() {
    let Some(model) = load_real_model(LlamaConfig::default()) else {
        return;
    };
    let mut session = model.create_session().unwrap();
    let err = session.prefill_tokens(&[]).unwrap_err();
    assert!(
        matches!(err, InferenceError::InvalidInput { .. }),
        "got: {err}"
    );
}

#[test]
fn out_of_range_token_is_invalid_input() {
    let Some(model) = load_real_model(LlamaConfig::default()) else {
        return;
    };
    let mut session = model.create_session().unwrap();
    let err = session.prefill_tokens(&[32000]).unwrap_err();
    assert!(
        matches!(err, InferenceError::InvalidInput { .. }),
        "got: {err}"
    );
    assert!(err.to_string().contains("32000"));
}

#[test]
fn generate_before_prefill_is_invalid_input() {
    let Some(model) = load_real_model(LlamaConfig::default()) else {
        return;
    };
    let mut session = model.create_session().unwrap();
    let err = session
        .generate(GenerationConfig::with_max_new_tokens(2))
        .unwrap_err();
    assert!(
        matches!(err, InferenceError::InvalidInput { .. }),
        "got: {err}"
    );
}

#[test]
fn prefill_past_max_seq_len_is_invalid_input() {
    let Some(model) = load_real_model(LlamaConfig::with_max_seq_len(2)) else {
        return;
    };
    let mut session = model.create_session().unwrap();
    let err = session.prefill_tokens(&[1, 2, 3]).unwrap_err();
    assert!(
        matches!(err, InferenceError::InvalidInput { .. }),
        "got: {err}"
    );
    assert!(err.to_string().contains("max_seq_len"));
}

#[test]
fn max_seq_len_above_context_length_fails_at_load() {
    let path = model_path();
    if !path.exists() {
        eprintln!("skipping: model file not found at {}", path.display());
        return;
    }
    let err = LlamaModel::load(&path, LlamaConfig::with_max_seq_len(4096)).unwrap_err();
    assert!(
        matches!(err, EngineError::InvalidConfig { .. }),
        "got: {err}"
    );
    assert!(err.to_string().contains("context_length"));
}

// --- Synthetic validation fixtures -------------------------------------------

fn tensor(name: &str, dimensions: Vec<u64>, dtype: GgufType) -> TensorInfo {
    TensorInfo {
        name: name.to_string(),
        dimensions,
        dtype,
        offset: 0,
        byte_length: 0,
    }
}

fn kv_u32(key: &str, value: u32) -> MetadataKv {
    MetadataKv {
        key: key.to_string(),
        value: MetadataValue::U32(value),
    }
}

fn kv_f32(key: &str, value: f32) -> MetadataKv {
    MetadataKv {
        key: key.to_string(),
        value: MetadataValue::F32(value),
    }
}

fn kv_str(key: &str, value: &str) -> MetadataKv {
    MetadataKv {
        key: key.to_string(),
        value: MetadataValue::String(value.to_string()),
    }
}

/// A minimal but complete 1-layer llama file: hidden 64,
/// heads 4, KV heads 2, head_dim 16, feed-forward 128,
/// vocab 128, context 256.
fn tiny_llama_file() -> GgufFile {
    let mut tensors = vec![
        tensor("token_embd.weight", vec![64, 128], GgufType::Q8_0),
        tensor("output_norm.weight", vec![64], GgufType::F32),
        tensor("output.weight", vec![64, 128], GgufType::Q8_0),
    ];
    for suffix in ["attn_norm.weight", "ffn_norm.weight"] {
        tensors.push(tensor(&format!("blk.0.{suffix}"), vec![64], GgufType::F32));
    }
    for (suffix, dims) in [
        ("attn_q.weight", vec![64, 64]),
        ("attn_k.weight", vec![64, 32]),
        ("attn_v.weight", vec![64, 32]),
        ("attn_output.weight", vec![64, 64]),
        ("ffn_gate.weight", vec![64, 128]),
        ("ffn_up.weight", vec![64, 128]),
        ("ffn_down.weight", vec![128, 64]),
    ] {
        tensors.push(tensor(&format!("blk.0.{suffix}"), dims, GgufType::Q8_0));
    }
    GgufFile {
        version: 3,
        metadata: vec![
            kv_str("general.architecture", "llama"),
            kv_u32("llama.context_length", 256),
            kv_u32("llama.embedding_length", 64),
            kv_u32("llama.block_count", 1),
            kv_u32("llama.feed_forward_length", 128),
            kv_u32("llama.attention.head_count", 4),
            kv_u32("llama.attention.head_count_kv", 2),
            kv_u32("llama.vocab_size", 128),
            kv_f32("llama.rope.freq_base", 10_000.0),
            kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5),
            kv_u32("tokenizer.ggml.bos_token_id", 1),
            kv_u32("tokenizer.ggml.eos_token_id", 2),
        ],
        tensors,
        alignment: 32,
        data_start: 0,
        file_length: 0,
    }
}

fn tiny_info(file: &GgufFile) -> ModelInfo {
    ModelMetadata::from_gguf(file).unwrap()
}

#[test]
fn tiny_complete_llama_file_validates() {
    let file = tiny_llama_file();
    let info = tiny_info(&file);
    let dims = validate_llama_model(&file, &info).unwrap();
    assert_eq!(dims.hidden, 64);
    assert_eq!(dims.layers, 1);
    assert_eq!(dims.feed_forward, 128);
    assert_eq!(dims.heads, 4);
    assert_eq!(dims.kv_heads, 2);
    assert_eq!(dims.head_dim, 16);
    assert_eq!(dims.kv_dim, 32);
    assert_eq!(dims.vocab, 128);
    assert_eq!(dims.context_length, 256);
}

#[test]
fn unsupported_architecture_qwen_fails() {
    let mut file = tiny_llama_file();
    file.metadata[0] = kv_str("general.architecture", "qwen");
    let info = tiny_info(&file);
    let err = validate_llama_model(&file, &info).unwrap_err();
    assert!(
        matches!(err, EngineError::UnsupportedArchitecture { .. }),
        "expected UnsupportedArchitecture, got: {err}"
    );
    let message = err.to_string();
    assert!(
        message.contains("qwen"),
        "message names the arch: {message}"
    );
    assert!(
        message.contains("llama"),
        "message names the supported list: {message}"
    );
}

#[test]
fn unsupported_tensor_type_q4k_fails_naming_the_tensor() {
    let mut file = tiny_llama_file();
    for tensor in &mut file.tensors {
        if tensor.name == "blk.0.attn_q.weight" {
            tensor.dtype = GgufType::Q4K;
        }
    }
    let info = tiny_info(&file);
    let err = validate_llama_model(&file, &info).unwrap_err();
    assert!(
        matches!(err, EngineError::UnsupportedTensorType { .. }),
        "expected UnsupportedTensorType, got: {err}"
    );
    let message = err.to_string();
    assert!(
        message.contains("blk.0.attn_q.weight"),
        "message names the tensor: {message}"
    );
    assert!(message.contains("Q4K"), "message names the type: {message}");
}

#[test]
fn missing_layer_tensor_fails_naming_the_tensor() {
    let mut file = tiny_llama_file();
    file.tensors.retain(|t| t.name != "blk.0.ffn_down.weight");
    let info = tiny_info(&file);
    let err = validate_llama_model(&file, &info).unwrap_err();
    assert!(
        matches!(err, EngineError::InvalidConfig { .. }),
        "got: {err}"
    );
    assert!(err.to_string().contains("blk.0.ffn_down.weight"));
}

#[test]
fn missing_output_weight_fails() {
    let mut file = tiny_llama_file();
    file.tensors.retain(|t| t.name != "output.weight");
    let info = tiny_info(&file);
    let err = validate_llama_model(&file, &info).unwrap_err();
    assert!(
        matches!(err, EngineError::InvalidConfig { .. }),
        "got: {err}"
    );
    assert!(err.to_string().contains("output.weight"));
}

#[test]
fn missing_kv_head_count_fails_naming_the_key() {
    let mut file = tiny_llama_file();
    file.metadata
        .retain(|kv| kv.key != "llama.attention.head_count_kv");
    let info = tiny_info(&file);
    let err = validate_llama_model(&file, &info).unwrap_err();
    assert!(
        matches!(err, EngineError::InvalidConfig { .. }),
        "got: {err}"
    );
    assert!(err.to_string().contains("llama.attention.head_count_kv"));
}

#[test]
fn wrong_tensor_dimensions_fail_as_invalid_shape() {
    let mut file = tiny_llama_file();
    for tensor in &mut file.tensors {
        if tensor.name == "blk.0.attn_k.weight" {
            tensor.dimensions = vec![64, 64];
        }
    }
    let info = tiny_info(&file);
    let err = validate_llama_model(&file, &info).unwrap_err();
    assert!(
        matches!(err, EngineError::InvalidShape { .. }),
        "expected InvalidShape, got: {err}"
    );
    assert!(err.to_string().contains("blk.0.attn_k.weight"));
}

#[test]
fn hidden_not_divisible_by_heads_fails() {
    let mut file = tiny_llama_file();
    for kv in &mut file.metadata {
        if kv.key == "llama.attention.head_count" {
            *kv = kv_u32("llama.attention.head_count", 3);
        }
    }
    let info = tiny_info(&file);
    let err = validate_llama_model(&file, &info).unwrap_err();
    assert!(
        matches!(err, EngineError::InvalidConfig { .. }),
        "got: {err}"
    );
    assert!(err.to_string().contains("divisible"));
}
