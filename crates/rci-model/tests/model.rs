//! Tests for `rci-model`: GGUF metadata extraction and the
//! architecture registry. All fixtures are synthetic — no real
//! model file is needed (real model loading is M2).

use rci_core::EngineError;
use rci_gguf::{GgufFile, GgufType, MetadataKv, MetadataValue, TensorInfo};
use rci_model::{
    ArchitectureEntry, ArchitectureRegistry, ModelInfo, ModelMetadata, TensorRequirement,
};

// --- Fixture builders --------------------------------------------------------

fn tensor(name: &str) -> TensorInfo {
    TensorInfo {
        name: name.to_string(),
        dimensions: vec![4],
        dtype: GgufType::F32,
        offset: 0,
        byte_length: 16,
    }
}

fn kv_u32(key: &str, value: u32) -> MetadataKv {
    MetadataKv {
        key: key.to_string(),
        value: MetadataValue::U32(value),
    }
}

fn kv_str(key: &str, value: &str) -> MetadataKv {
    MetadataKv {
        key: key.to_string(),
        value: MetadataValue::String(value.to_string()),
    }
}

fn kv_f32(key: &str, value: f32) -> MetadataKv {
    MetadataKv {
        key: key.to_string(),
        value: MetadataValue::F32(value),
    }
}

/// A complete synthetic llama GGUF file.
fn llama_file() -> GgufFile {
    GgufFile {
        version: 3,
        metadata: vec![
            kv_str("general.architecture", "llama"),
            kv_u32("llama.context_length", 4096),
            kv_u32("llama.embedding_length", 512),
            kv_u32("llama.block_count", 4),
            kv_u32("llama.feed_forward_length", 1024),
            kv_u32("llama.attention.head_count", 8),
            kv_u32("llama.attention.head_count_kv", 2),
            kv_u32("llama.vocab_size", 32000),
            kv_f32("llama.rope.freq_base", 10_000.0),
            kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5),
            kv_u32("tokenizer.ggml.bos_token_id", 1),
            kv_u32("tokenizer.ggml.eos_token_id", 2),
        ],
        tensors: vec![
            tensor("token_embd.weight"),
            tensor("blk.0.attn_norm.weight"),
            tensor("blk.0.attn_q.weight"),
            tensor("blk.3.attn_norm.weight"),
            tensor("output.weight"),
        ],
        alignment: 32,
        data_start: 0,
        file_length: 0,
    }
}

/// A complete synthetic llama [`ModelInfo`], built directly.
fn llama_info() -> ModelInfo {
    ModelInfo {
        architecture: "llama".to_string(),
        context_length: Some(4096),
        embedding_length: Some(512),
        block_count: Some(4),
        feed_forward_length: Some(1024),
        attention_head_count: Some(8),
        attention_head_count_kv: Some(2),
        vocab_size: Some(32000),
        rope_freq_base: Some(10_000.0),
        layer_norm_rms_epsilon: Some(1e-5),
        bos_token_id: Some(1),
        eos_token_id: Some(2),
        tensor_count: 3,
        tensor_names: vec![
            "token_embd.weight".to_string(),
            "blk.0.attn_norm.weight".to_string(),
            "output.weight".to_string(),
        ],
    }
}

// --- Metadata extraction -----------------------------------------------------

#[test]
fn extracts_all_fields_from_llama_file() {
    let info = ModelMetadata::from_gguf(&llama_file()).unwrap();
    assert_eq!(info.architecture, "llama");
    assert_eq!(info.context_length, Some(4096));
    assert_eq!(info.embedding_length, Some(512));
    assert_eq!(info.block_count, Some(4));
    assert_eq!(info.feed_forward_length, Some(1024));
    assert_eq!(info.attention_head_count, Some(8));
    assert_eq!(info.attention_head_count_kv, Some(2));
    assert_eq!(info.vocab_size, Some(32000));
    assert_eq!(info.rope_freq_base, Some(10_000.0));
    assert_eq!(info.layer_norm_rms_epsilon, Some(1e-5));
    assert_eq!(info.bos_token_id, Some(1));
    assert_eq!(info.eos_token_id, Some(2));
    assert_eq!(info.tensor_count, 5);
    assert_eq!(
        info.tensor_names(),
        [
            "token_embd.weight",
            "blk.0.attn_norm.weight",
            "blk.0.attn_q.weight",
            "blk.3.attn_norm.weight",
            "output.weight",
        ]
    );
    assert!(info.has_tensor("token_embd.weight"));
    assert!(info.has_tensor("blk.3.attn_norm.weight"));
    assert!(!info.has_tensor("blk.1.attn_norm.weight"));
    assert!(info.has_tensor_with_prefix("blk."));
    assert!(!info.has_tensor_with_prefix("missing."));
}

#[test]
fn absent_optional_keys_become_none() {
    let mut file = llama_file();
    file.metadata
        .retain(|kv| kv.key == "general.architecture" || kv.key == "llama.embedding_length");
    file.tensors.truncate(1);
    let info = ModelMetadata::from_gguf(&file).unwrap();
    assert_eq!(info.architecture, "llama");
    assert_eq!(info.embedding_length, Some(512));
    assert_eq!(info.context_length, None);
    assert_eq!(info.block_count, None);
    assert_eq!(info.feed_forward_length, None);
    assert_eq!(info.attention_head_count, None);
    assert_eq!(info.attention_head_count_kv, None);
    assert_eq!(info.vocab_size, None);
    assert_eq!(info.rope_freq_base, None);
    assert_eq!(info.layer_norm_rms_epsilon, None);
    assert_eq!(info.bos_token_id, None);
    assert_eq!(info.eos_token_id, None);
    assert_eq!(info.tensor_count, 1);
}

#[test]
fn missing_architecture_fails_with_actionable_message() {
    let mut file = llama_file();
    file.metadata.retain(|kv| kv.key != "general.architecture");
    let err = ModelMetadata::from_gguf(&file).unwrap_err();
    assert!(matches!(err, EngineError::InvalidConfig { .. }));
    let message = err.to_string();
    assert!(
        message.contains("general.architecture"),
        "message names the missing key: {message}"
    );
}

#[test]
fn empty_architecture_fails() {
    let mut file = llama_file();
    file.metadata[0] = kv_str("general.architecture", "");
    let err = ModelMetadata::from_gguf(&file).unwrap_err();
    assert!(matches!(err, EngineError::InvalidConfig { .. }));
}

#[test]
fn wrong_typed_numeric_value_is_treated_as_absent() {
    // embedding_length stored as a string is not a number;
    // extraction leaves it None (the registry then rejects it).
    let mut file = llama_file();
    for kv in &mut file.metadata {
        if kv.key == "llama.embedding_length" {
            *kv = kv_str("llama.embedding_length", "512");
        }
    }
    let info = ModelMetadata::from_gguf(&file).unwrap();
    assert_eq!(info.embedding_length, None);
    let err = ArchitectureRegistry::builtin().validate(&info).unwrap_err();
    assert!(err.to_string().contains("llama.embedding_length"));
}

#[test]
fn u64_typed_numeric_value_is_accepted() {
    let mut file = llama_file();
    for kv in &mut file.metadata {
        if kv.key == "llama.block_count" {
            *kv = MetadataKv {
                key: kv.key.clone(),
                value: MetadataValue::U64(4),
            };
        }
    }
    let info = ModelMetadata::from_gguf(&file).unwrap();
    assert_eq!(info.block_count, Some(4));
}

#[test]
fn zero_or_absurd_dimensions_fail() {
    for (key, value) in [
        ("llama.embedding_length", 0),
        ("llama.embedding_length", 1_000_001),
        ("llama.block_count", 0),
        ("llama.block_count", 10_001),
        ("llama.context_length", 0),
        ("llama.vocab_size", 0),
        ("llama.vocab_size", 10_000_001),
        ("llama.feed_forward_length", 0),
        ("llama.attention.head_count", 0),
    ] {
        let mut file = llama_file();
        for kv in &mut file.metadata {
            if kv.key == key {
                *kv = kv_u32(key, value);
            }
        }
        let err = ModelMetadata::from_gguf(&file).unwrap_err();
        assert!(
            matches!(err, EngineError::InvalidConfig { .. }),
            "{key}={value}"
        );
        let message = err.to_string();
        assert!(
            message.contains(key),
            "message names the bad key: {message}"
        );
    }
}

#[test]
fn vocab_size_derived_from_tokenizer_tokens_array() {
    // The TinyLlama file has no `llama.vocab_size`; the
    // vocabulary size comes from `tokenizer.ggml.tokens`.
    let mut file = llama_file();
    file.metadata.retain(|kv| kv.key != "llama.vocab_size");
    file.metadata.push(MetadataKv {
        key: "tokenizer.ggml.tokens".to_string(),
        value: MetadataValue::Array(vec![
            MetadataValue::String("a".to_string()),
            MetadataValue::String("b".to_string()),
            MetadataValue::String("c".to_string()),
        ]),
    });
    let info = ModelMetadata::from_gguf(&file).unwrap();
    assert_eq!(info.vocab_size, Some(3));
}

#[test]
fn explicit_vocab_size_wins_over_tokens_array() {
    let mut file = llama_file();
    file.metadata.push(MetadataKv {
        key: "tokenizer.ggml.tokens".to_string(),
        value: MetadataValue::Array(vec![MetadataValue::String("a".to_string())]),
    });
    let info = ModelMetadata::from_gguf(&file).unwrap();
    assert_eq!(info.vocab_size, Some(32000));
}

#[test]
fn non_positive_epsilon_or_theta_fails() {
    for (key, value) in [
        ("llama.attention.layer_norm_rms_epsilon", 0.0),
        ("llama.attention.layer_norm_rms_epsilon", -1e-5),
        ("llama.rope.freq_base", 0.0),
        ("llama.rope.freq_base", f32::NAN),
    ] {
        let mut file = llama_file();
        for kv in &mut file.metadata {
            if kv.key == key {
                *kv = kv_f32(key, value);
            }
        }
        let err = ModelMetadata::from_gguf(&file).unwrap_err();
        assert!(
            matches!(err, EngineError::InvalidConfig { .. }),
            "{key}={value}"
        );
        assert!(err.to_string().contains(key), "{key}={value}");
    }
}

#[test]
fn zero_kv_head_count_fails() {
    let mut file = llama_file();
    for kv in &mut file.metadata {
        if kv.key == "llama.attention.head_count_kv" {
            *kv = kv_u32("llama.attention.head_count_kv", 0);
        }
    }
    let err = ModelMetadata::from_gguf(&file).unwrap_err();
    assert!(matches!(err, EngineError::InvalidConfig { .. }));
    assert!(err.to_string().contains("head_count_kv"));
}

// --- Registry ----------------------------------------------------------------

#[test]
fn builtin_registry_supports_llama_only() {
    let registry = ArchitectureRegistry::builtin();
    assert_eq!(registry.supported_architectures(), vec!["llama"]);
    assert!(registry.lookup("llama").is_some());
    assert!(registry.lookup("qwen").is_none());
}

#[test]
fn llama_validation_passes_on_complete_info() {
    ArchitectureRegistry::builtin()
        .validate(&llama_info())
        .unwrap();
}

#[test]
fn llama_validation_passes_on_extracted_file() {
    let info = ModelMetadata::from_gguf(&llama_file()).unwrap();
    ArchitectureRegistry::builtin().validate(&info).unwrap();
}

#[test]
fn missing_embedding_length_fails_naming_the_key() {
    let mut info = llama_info();
    info.embedding_length = None;
    let err = ArchitectureRegistry::builtin().validate(&info).unwrap_err();
    assert!(matches!(err, EngineError::InvalidConfig { .. }));
    let message = err.to_string();
    assert!(
        message.contains("llama.embedding_length"),
        "message names the missing key: {message}"
    );
}

#[test]
fn missing_block_count_fails_naming_the_key() {
    let mut info = llama_info();
    info.block_count = None;
    let err = ArchitectureRegistry::builtin().validate(&info).unwrap_err();
    assert!(err.to_string().contains("llama.block_count"));
}

#[test]
fn missing_embedding_tensor_fails_naming_the_tensor() {
    let mut info = llama_info();
    info.tensor_names.retain(|n| n != "token_embd.weight");
    info.tensor_count = info.tensor_names.len();
    let err = ArchitectureRegistry::builtin().validate(&info).unwrap_err();
    assert!(matches!(err, EngineError::InvalidConfig { .. }));
    let message = err.to_string();
    assert!(
        message.contains("token_embd.weight"),
        "message names the missing tensor: {message}"
    );
}

#[test]
fn missing_block_attn_norm_tensor_fails() {
    let mut info = llama_info();
    info.tensor_names.retain(|n| !n.contains("attn_norm"));
    info.tensor_count = info.tensor_names.len();
    let err = ArchitectureRegistry::builtin().validate(&info).unwrap_err();
    assert!(err.to_string().contains("attn_norm.weight"));
}

#[test]
fn later_block_attn_norm_satisfies_the_block_requirement() {
    // The requirement is blk.<N>.attn_norm.weight for *some* N,
    // not necessarily block 0.
    let mut info = llama_info();
    info.tensor_names = vec![
        "token_embd.weight".to_string(),
        "blk.12.attn_norm.weight".to_string(),
    ];
    info.tensor_count = 2;
    ArchitectureRegistry::builtin().validate(&info).unwrap();
}

#[test]
fn unknown_architecture_qwen_is_rejected_actionably() {
    let mut info = llama_info();
    info.architecture = "qwen".to_string();
    let err = ArchitectureRegistry::builtin().validate(&info).unwrap_err();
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
fn custom_entry_can_be_registered_and_looked_up() {
    let mut registry = ArchitectureRegistry::new();
    assert!(registry.supported_architectures().is_empty());
    registry.register(ArchitectureEntry {
        name: "test-arch",
        required_metadata_keys: &["llama.vocab_size"],
        required_tensor_patterns: &[TensorRequirement::Prefix("test.")],
    });
    assert_eq!(registry.supported_architectures(), vec!["test-arch"]);
    let mut info = llama_info();
    info.architecture = "test-arch".to_string();
    info.tensor_names = vec!["test.weight".to_string()];
    info.tensor_count = 1;
    registry.validate(&info).unwrap();

    // Re-registering the same name replaces the entry.
    registry.register(ArchitectureEntry {
        name: "test-arch",
        required_metadata_keys: &[],
        required_tensor_patterns: &[],
    });
    assert_eq!(registry.supported_architectures(), vec!["test-arch"]);
    let mut bare = llama_info();
    bare.architecture = "test-arch".to_string();
    bare.tensor_names = vec![];
    bare.tensor_count = 0;
    bare.vocab_size = None;
    registry.validate(&bare).unwrap();
}

#[test]
fn tensor_requirement_matching() {
    assert!(TensorRequirement::Exact("token_embd.weight").matches("token_embd.weight"));
    assert!(!TensorRequirement::Exact("token_embd.weight").matches("token_embd.weight2"));
    assert!(TensorRequirement::Prefix("blk.").matches("blk.0.attn_q.weight"));
    assert!(!TensorRequirement::Prefix("blk.").matches("output.weight"));
    assert!(TensorRequirement::BlockSuffix("attn_norm.weight").matches("blk.0.attn_norm.weight"));
    assert!(TensorRequirement::BlockSuffix("attn_norm.weight").matches("blk.12.attn_norm.weight"));
    assert!(!TensorRequirement::BlockSuffix("attn_norm.weight").matches("blk.attn_norm.weight"));
    assert!(!TensorRequirement::BlockSuffix("attn_norm.weight").matches("blk.x.attn_norm.weight"));
    assert!(!TensorRequirement::BlockSuffix("attn_norm.weight").matches("blk.0.attn_q.weight"));
}

// ---------------------------------------------------------------------
// M4: the rci-quant descriptor table and the GGUF parser's ggml type
// table must agree on block layout, so the two tables cannot drift
// apart silently. rci-quant cannot depend on rci-gguf (layering),
// so the check lives here, where both crates are visible.
// ---------------------------------------------------------------------

#[test]
fn quant_descriptors_agree_with_gguf_type_table() {
    use rci_quant::descriptor;
    use rci_tensor::DType;

    for (dtype, gguf_type) in [
        (DType::Q8_0, GgufType::Q8_0),
        (DType::Q4_0, GgufType::Q4_0),
        (DType::F16, GgufType::F16),
        (DType::F32, GgufType::F32),
    ] {
        let desc = descriptor(dtype).expect("descriptor for a supported dtype");
        let (elements, bytes) = gguf_type.block();
        assert_eq!(
            (desc.block_elements as u64, desc.block_bytes as u64),
            (elements, bytes),
            "{dtype:?} descriptor disagrees with the GGUF type table"
        );
    }
}

#[test]
fn gguf_table_pins_block_sizes_for_unsupported_quant_types() {
    use rci_quant::descriptor;

    // Spot-checks on the GGUF table for types rci-quant does
    // not implement: if either table changes, the descriptor
    // cross-check above (or this test) catches the drift.
    // K-quants and IQ variants are 256-element blocks; the
    // Q4_1/Q5_x/Q8_1 family are 32-element blocks.
    assert_eq!(GgufType::Q4_1.block(), (32, 20));
    assert_eq!(GgufType::Q5_0.block(), (32, 22));
    assert_eq!(GgufType::Q8_1.block(), (32, 36));
    assert_eq!(GgufType::Q2K.block(), (256, 84));
    assert_eq!(GgufType::Q4K.block(), (256, 144));
    assert_eq!(GgufType::Q8K.block(), (256, 292));
    assert_eq!(GgufType::Iq4Xs.block(), (256, 136));
    assert_eq!(GgufType::Iq2Xs.block(), (256, 74));

    // And the plain types that exist in DType but have no
    // quant descriptor are rejected explicitly.
    assert_eq!(descriptor(rci_tensor::DType::Bf16), None);
    assert_eq!(descriptor(rci_tensor::DType::F64), None);
}
