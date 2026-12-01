//! Model metadata extracted from a GGUF file.
//!
//! M1, slice 4. [`ModelInfo`] is the architecture-independent
//! summary of a model file: which architecture it claims to be,
//! its dimensions, and the inventory of tensor names. It is
//! metadata only — no tensor data is loaded here (that is M2).
//!
//! GGUF files are untrusted input, so every numeric value taken
//! from metadata is range-checked here before it is trusted:
//! a zero or absurd dimension is rejected with
//! [`EngineError::InvalidConfig`] instead of being carried
//! forward. A key that is absent is left as `None`; deciding
//! whether a missing key is an error is the registry's job
//! (see [`crate::registry`]).

use rci_core::EngineError;
use rci_gguf::{GgufFile, MetadataValue};

/// Maximum sane `llama.embedding_length` (hidden size).
/// Real models are far below this; anything larger is a corrupt
/// or hostile metadata value, not a model.
pub const MAX_EMBEDDING_LENGTH: u32 = 1_000_000;

/// Maximum sane `llama.block_count` (layer count).
pub const MAX_BLOCK_COUNT: u32 = 10_000;

/// Maximum sane `llama.context_length`.
pub const MAX_CONTEXT_LENGTH: u32 = 10_000_000;

/// Maximum sane `llama.feed_forward_length`.
pub const MAX_FEED_FORWARD_LENGTH: u32 = 1_000_000;

/// Maximum sane `llama.attention.head_count`.
pub const MAX_ATTENTION_HEAD_COUNT: u32 = 10_000;

/// Maximum sane `llama.attention.head_count_kv`.
pub const MAX_ATTENTION_HEAD_COUNT_KV: u32 = 10_000;

/// Maximum sane `llama.vocab_size`.
pub const MAX_VOCAB_SIZE: u32 = 10_000_000;

/// Architecture-independent summary of a model file.
///
/// Built from a parsed [`GgufFile`] by [`ModelMetadata::from_gguf`],
/// or constructed directly in tests. Every dimension is optional:
/// a missing GGUF key leaves the field `None` rather than failing,
/// so callers can distinguish "absent" from "invalid" (an invalid
/// value fails extraction outright).
#[derive(Clone, Debug, PartialEq)]
pub struct ModelInfo {
    /// Architecture string from `general.architecture` (e.g. `"llama"`).
    pub architecture: String,
    /// `llama.context_length`, if present.
    pub context_length: Option<u32>,
    /// `llama.embedding_length` (hidden size), if present.
    pub embedding_length: Option<u32>,
    /// `llama.block_count` (layer count), if present.
    pub block_count: Option<u32>,
    /// `llama.feed_forward_length`, if present.
    pub feed_forward_length: Option<u32>,
    /// `llama.attention.head_count`, if present.
    pub attention_head_count: Option<u32>,
    /// `llama.attention.head_count_kv`, if present.
    pub attention_head_count_kv: Option<u32>,
    /// `llama.vocab_size`, if present — or, when that key is
    /// absent (as in the TinyLlama file), the length of the
    /// `tokenizer.ggml.tokens` array.
    pub vocab_size: Option<u32>,
    /// `llama.rope.freq_base`, if present.
    pub rope_freq_base: Option<f32>,
    /// `llama.attention.layer_norm_rms_epsilon`, if present.
    pub layer_norm_rms_epsilon: Option<f32>,
    /// `tokenizer.ggml.bos_token_id`, if present.
    pub bos_token_id: Option<u32>,
    /// `tokenizer.ggml.eos_token_id`, if present.
    pub eos_token_id: Option<u32>,
    /// Number of tensors in the file (length of [`Self::tensor_names`]).
    pub tensor_count: usize,
    /// Names of every tensor in the file, in directory order.
    pub tensor_names: Vec<String>,
}

impl ModelInfo {
    /// The tensor names in this model, in directory order.
    #[must_use]
    pub fn tensor_names(&self) -> &[String] {
        &self.tensor_names
    }

    /// Whether a tensor with exactly this name is present.
    #[must_use]
    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensor_names.iter().any(|n| n == name)
    }

    /// Whether any tensor name starts with the given prefix.
    #[must_use]
    pub fn has_tensor_with_prefix(&self, prefix: &str) -> bool {
        self.tensor_names.iter().any(|n| n.starts_with(prefix))
    }
}

/// Extracts [`ModelInfo`] from a parsed GGUF file.
///
/// This is a namespace type: construct no value, call
/// [`ModelMetadata::from_gguf`].
pub struct ModelMetadata;

impl ModelMetadata {
    /// Build a [`ModelInfo`] from a parsed GGUF file.
    ///
    /// Missing optional keys leave the corresponding field `None`.
    /// A missing or empty `general.architecture` fails, because
    /// without an architecture the file cannot be classified at
    /// all. A present numeric value outside its sane range fails:
    /// GGUF metadata is untrusted, and a zero or absurd dimension
    /// must not propagate into allocation or shape decisions.
    ///
    /// Numeric keys are read leniently across integer widths
    /// (`U32`, `U64`, `I32`, `I64` that fit in `u32`); a value
    /// stored under any other type (string, float, array, bool)
    /// is treated as absent, not as an error.
    ///
    /// # Errors
    ///
    /// [`EngineError::InvalidConfig`] when `general.architecture`
    /// is missing or empty, or when a present dimension is zero
    /// or above its sane maximum.
    pub fn from_gguf(file: &GgufFile) -> Result<ModelInfo, EngineError> {
        let Some(architecture) = file.architecture() else {
            return Err(EngineError::InvalidConfig {
                reason: "missing required metadata key 'general.architecture': \
                    the GGUF file does not declare an architecture, so it cannot be \
                    classified; use a model file that sets 'general.architecture'"
                    .to_string(),
            });
        };
        if architecture.is_empty() {
            return Err(EngineError::InvalidConfig {
                reason: "metadata key 'general.architecture' is empty: \
                    the GGUF file declares no architecture; use a model file that \
                    sets 'general.architecture' to a non-empty string"
                    .to_string(),
            });
        }

        let context_length = read_u32(file, "llama.context_length");
        let embedding_length = read_u32(file, "llama.embedding_length");
        let block_count = read_u32(file, "llama.block_count");
        let feed_forward_length = read_u32(file, "llama.feed_forward_length");
        let attention_head_count = read_u32(file, "llama.attention.head_count");
        let attention_head_count_kv = read_u32(file, "llama.attention.head_count_kv");
        // `llama.vocab_size` is absent from some real files
        // (TinyLlama): fall back to the length of the tokenizer
        // tokens array, which is the vocabulary by definition.
        let mut vocab_size = read_u32(file, "llama.vocab_size");
        if vocab_size.is_none() {
            if let Some(MetadataValue::Array(tokens)) = file.metadata("tokenizer.ggml.tokens") {
                let len = tokens.len();
                if len == 0 || len > MAX_VOCAB_SIZE as usize {
                    return Err(EngineError::InvalidConfig {
                        reason: format!(
                            "metadata key 'tokenizer.ggml.tokens' has {len} entries, but the \
                            vocabulary size must be between 1 and {MAX_VOCAB_SIZE} (and \
                            'llama.vocab_size' is absent, so the tokens array is the only \
                            source of the vocabulary size): the GGUF file's metadata is \
                            corrupt or not a model this build understands"
                        ),
                    });
                }
                vocab_size = Some(len as u32);
            }
        }
        let rope_freq_base = read_f32(file, "llama.rope.freq_base");
        let layer_norm_rms_epsilon = read_f32(file, "llama.attention.layer_norm_rms_epsilon");
        let bos_token_id = read_u32(file, "tokenizer.ggml.bos_token_id");
        let eos_token_id = read_u32(file, "tokenizer.ggml.eos_token_id");

        check_range("llama.context_length", context_length, MAX_CONTEXT_LENGTH)?;
        check_range(
            "llama.embedding_length",
            embedding_length,
            MAX_EMBEDDING_LENGTH,
        )?;
        check_range("llama.block_count", block_count, MAX_BLOCK_COUNT)?;
        check_range(
            "llama.feed_forward_length",
            feed_forward_length,
            MAX_FEED_FORWARD_LENGTH,
        )?;
        check_range(
            "llama.attention.head_count",
            attention_head_count,
            MAX_ATTENTION_HEAD_COUNT,
        )?;
        check_range(
            "llama.attention.head_count_kv",
            attention_head_count_kv,
            MAX_ATTENTION_HEAD_COUNT_KV,
        )?;
        check_range("llama.vocab_size", vocab_size, MAX_VOCAB_SIZE)?;
        check_positive_f32("llama.rope.freq_base", rope_freq_base)?;
        check_positive_f32(
            "llama.attention.layer_norm_rms_epsilon",
            layer_norm_rms_epsilon,
        )?;

        Ok(ModelInfo {
            architecture: architecture.to_string(),
            context_length,
            embedding_length,
            block_count,
            feed_forward_length,
            attention_head_count,
            attention_head_count_kv,
            vocab_size,
            rope_freq_base,
            layer_norm_rms_epsilon,
            bos_token_id,
            eos_token_id,
            tensor_count: file.tensors.len(),
            tensor_names: file.tensors.iter().map(|t| t.name.clone()).collect(),
        })
    }
}

/// Read a metadata key as a `u32`, accepting any integer width
/// that fits. Absent keys and non-integer values yield `None`.
fn read_u32(file: &GgufFile, key: &str) -> Option<u32> {
    let value = file.metadata(key)?;
    match value {
        MetadataValue::U32(v) => Some(*v),
        MetadataValue::U64(v) => u32::try_from(*v).ok(),
        MetadataValue::I32(v) => u32::try_from(*v).ok(),
        MetadataValue::I64(v) => u32::try_from(*v).ok(),
        _ => None,
    }
}

/// Read a metadata key as an `f32`, accepting `F32` and `F64`
/// values. Absent keys and non-float values yield `None`.
fn read_f32(file: &GgufFile, key: &str) -> Option<f32> {
    let value = file.metadata(key)?;
    match value {
        MetadataValue::F32(v) => Some(*v),
        MetadataValue::F64(v) => Some(*v as f32),
        _ => None,
    }
}

/// Reject a present float that is not finite and positive
/// (a RoPE base or RMSNorm epsilon must be). `None` (absent
/// key) always passes; callers that need the value apply a
/// documented default instead.
fn check_positive_f32(key: &str, value: Option<f32>) -> Result<(), EngineError> {
    let Some(value) = value else {
        return Ok(());
    };
    if !value.is_finite() || value <= 0.0 {
        return Err(EngineError::InvalidConfig {
            reason: format!(
                "metadata key '{key}' has value {value}, but it must be finite and positive: \
                the GGUF file's metadata is corrupt or not a model this build understands; \
                use a model file with a sane '{key}'"
            ),
        });
    }
    Ok(())
}

/// Reject a present dimension that is zero or above `max`.
/// `None` (absent key) always passes; absence is the
/// registry's concern, not extraction's.
fn check_range(key: &str, value: Option<u32>, max: u32) -> Result<(), EngineError> {
    let Some(value) = value else {
        return Ok(());
    };
    if value == 0 || value > max {
        return Err(EngineError::InvalidConfig {
            reason: format!(
                "metadata key '{key}' has value {value}, but it must be between 1 and {max}: \
                the GGUF file's metadata is corrupt or not a model this build understands; \
                use a model file with a sane '{key}'"
            ),
        });
    }
    Ok(())
}
