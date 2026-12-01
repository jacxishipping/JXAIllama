//! Llama model loading, forward pass, and session (`LlamaModel`,
//! `LlamaSession`).
//!
//! M2, slice 5. A [`LlamaModel`] memory-maps a GGUF file and
//! keeps the weights mapped for its whole lifetime: weights are
//! never expanded to a full F32 copy (a 1.1B-parameter model
//! would need ~4.4 GB). Each GEMV dequantizes one weight row at
//! a time into session scratch via [`rci_quant::quantized_gemv`],
//! and embedding lookup dequantizes a single column of
//! `token_embd.weight`.
//!
//! ggml weight layout: a weight with GGUF dimensions
//! `[in_features, out_features]` is contiguous over the input
//! dimension, so GEMV row `j` is the `j`-th contiguous chunk and
//! token `t`'s embedding is the contiguous chunk starting at
//! `t * row_bytes(dtype, hidden)` inside `token_embd.weight`.
//!
//! Validation choice (documented): the `llama` registry entry
//! stays minimal (M1 — it only classifies a file), and the full
//! load-time validation lives here in
//! [`validate_llama_model`]: every required dimension, the full
//! per-layer tensor inventory, every weight tensor's dtype
//! (Q8_0, Q4_0 or F32 only) and dimensions. Keeping the
//! registry minimal preserves the M1 registry tests and the
//! distinction between "classifiable as llama" and "loadable
//! as a complete TinyLlama model".
//!
//! Defaults: when the file omits `llama.rope.freq_base` or
//! `llama.attention.layer_norm_rms_epsilon`, the llama.cpp
//! defaults are used (theta 10000.0, epsilon 1e-5) instead of
//! failing — those keys are optional in GGUF; the TinyLlama
//! file sets both, and the values actually used are exposed on
//! the model. When `tokenizer.ggml.eos_token_id` is absent,
//! there is no EOS id and `stop_on_eos` generation never stops
//! early on EOS.
//!
//! Session rule: prefill and generate simply continue appending
//! at the current position — a session never rewinds on its
//! own, so prefill after generate is legal and continues the
//! sequence (positions are tracked, and the KV cache enforces
//! in-order appends with no gaps). [`LlamaSession::reset`] is
//! the only way to restart a sequence from position 0. A
//! forward step that fails part-way through a prefill leaves
//! the session partially advanced; reset before reusing it.
//!
//! M3 Slice 3 — SIMD wiring: the forward pass runs RMSNorm
//! through the `rci-kernels` registry
//! ([`rci_kernels::Registry::rmsnorm`], AVX2 on this machine)
//! and every GEMV through [`rci_quant::quantized_gemv`]
//! (AVX2 Q8_0 on this machine). The scalar paths remain the
//! correctness oracles, and the dispatched kernels are
//! deterministic for a given machine — but SIMD reorders
//! accumulation, so logits may differ from an M2 scalar run
//! within the M3 tolerance (≤ 1e-4 relative). Two fresh
//! sessions on the same machine still produce bitwise-identical
//! logits, because they take the same dispatched path.
//!
//! No `unsafe` code in this module. No `Engine::load_model`
//! is added here: that abstraction is deferred to M9 (see
//! `docs/M2_PLAN.md`).

use std::collections::HashMap;
use std::path::Path;

use rci_attention::{KvCache, apply_rope, attend};
use rci_core::{EngineError, InferenceError};
use rci_gguf::{GgufFile, GgufType, TensorInfo};
use rci_kernels::{FeatureSet, Registry, SelectionReport, add_in_place, mul, silu};
use rci_memory::MappedFile;
use rci_quant::{dequantize, quantized_gemv, row_bytes};
use rci_tensor::DType;

use crate::metadata::{ModelInfo, ModelMetadata};
use crate::registry::ArchitectureRegistry;

/// RoPE frequency base used when `llama.rope.freq_base` is
/// absent (the llama.cpp default).
pub const DEFAULT_ROPE_FREQ_BASE: f32 = 10_000.0;

/// RMSNorm epsilon used when
/// `llama.attention.layer_norm_rms_epsilon` is absent (the
/// llama.cpp default).
pub const DEFAULT_RMS_NORM_EPS: f32 = 1e-5;

/// Configuration for [`LlamaModel::load`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LlamaConfig {
    /// Maximum sequence length for sessions of this model.
    /// Must be `> 0` and `<= context_length` from the file.
    pub max_seq_len: usize,
}

impl Default for LlamaConfig {
    fn default() -> Self {
        Self { max_seq_len: 2048 }
    }
}

impl LlamaConfig {
    /// A config with the given maximum sequence length.
    #[must_use]
    pub fn with_max_seq_len(max_seq_len: usize) -> Self {
        Self { max_seq_len }
    }
}

/// Resolved, validated Llama dimensions.
///
/// Returned by [`validate_llama_model`] so [`LlamaModel::load`]
/// and tests share one derivation of the shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LlamaDims {
    /// Hidden size (`llama.embedding_length`).
    pub hidden: usize,
    /// Layer count (`llama.block_count`).
    pub layers: usize,
    /// Feed-forward size (`llama.feed_forward_length`).
    pub feed_forward: usize,
    /// Attention heads (`llama.attention.head_count`).
    pub heads: usize,
    /// KV heads (`llama.attention.head_count_kv`).
    pub kv_heads: usize,
    /// Per-head dimension (`hidden / heads`).
    pub head_dim: usize,
    /// KV vector length (`kv_heads * head_dim`).
    pub kv_dim: usize,
    /// Vocabulary size.
    pub vocab: usize,
    /// Context length (`llama.context_length`).
    pub context_length: usize,
}

/// Result of [`LlamaSession::prefill_tokens`].
#[derive(Clone, Debug, PartialEq)]
pub struct PrefillResult {
    /// Logits of the last prefilled position, length `vocab`.
    pub logits: Vec<f32>,
    /// Number of tokens processed (== the prompt length).
    pub tokens_processed: usize,
}

/// Configuration for [`LlamaSession::generate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GenerationConfig {
    /// Maximum number of new tokens to generate.
    pub max_new_tokens: usize,
    /// Stop (without emitting it) when the greedy pick is EOS.
    pub stop_on_eos: bool,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 32,
            stop_on_eos: true,
        }
    }
}

impl GenerationConfig {
    /// A config generating at most `max_new_tokens` tokens,
    /// stopping at EOS.
    #[must_use]
    pub fn with_max_new_tokens(max_new_tokens: usize) -> Self {
        Self {
            max_new_tokens,
            stop_on_eos: true,
        }
    }
}

/// Result of [`LlamaSession::generate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerationResult {
    /// Newly generated token ids, NOT including the prompt and
    /// NOT including a terminating EOS (when `stop_on_eos`
    /// stopped generation, the EOS id itself is not emitted).
    pub tokens: Vec<u32>,
    /// Number of tokens generated (== `tokens.len()`).
    pub generated: usize,
    /// Whether generation stopped because the greedy pick was EOS.
    pub stopped_on_eos: bool,
}

/// Map a GGUF tensor type to the dtype the quant kernels
/// understand. Only Q8_0, Q4_0 and F32 have a quantized-GEMV
/// path; every other type (including F16, whose decoder exists
/// but which has no GEMV path) is rejected at load time.
fn supported_dtype(dtype: GgufType) -> Option<DType> {
    match dtype {
        GgufType::F32 => Some(DType::F32),
        GgufType::Q8_0 => Some(DType::Q8_0),
        GgufType::Q4_0 => Some(DType::Q4_0),
        _ => None,
    }
}

/// The per-layer tensor suffixes of a Llama block, as
/// `(suffix, cols, rows)` in GGUF dimension order
/// `[in_features, out_features]`; `rows == 0` marks a 1-D
/// norm tensor with `cols` elements.
fn layer_suffixes(dims: &LlamaDims) -> [(&'static str, usize, usize); 9] {
    let h = dims.hidden;
    let kv = dims.kv_dim;
    let ff = dims.feed_forward;
    [
        ("attn_norm.weight", h, 0),
        ("attn_q.weight", h, h),
        ("attn_k.weight", h, kv),
        ("attn_v.weight", h, kv),
        ("attn_output.weight", h, h),
        ("ffn_norm.weight", h, 0),
        ("ffn_gate.weight", h, ff),
        ("ffn_up.weight", h, ff),
        ("ffn_down.weight", ff, h),
    ]
}

/// Expected GGUF dimensions for one tensor.
fn expected_dims(cols: usize, rows: usize) -> Vec<u64> {
    if rows == 0 {
        vec![cols as u64]
    } else {
        vec![cols as u64, rows as u64]
    }
}

/// Full load-time validation of a parsed Llama GGUF file.
///
/// Runs the registry check first (unsupported architecture is
/// [`EngineError::UnsupportedArchitecture`], missing minimal
/// keys/tensors are [`EngineError::InvalidConfig`]), then
/// requires the full dimension set
/// (`llama.embedding_length`, `llama.block_count`,
/// `llama.feed_forward_length`, `llama.attention.head_count`,
/// `llama.attention.head_count_kv`, `llama.context_length`,
/// vocab size), the complete tensor inventory (all nine
/// per-layer tensors for every layer, plus
/// `token_embd.weight`, `output_norm.weight`, `output.weight`),
/// and validates every required tensor's dtype (Q8_0, Q4_0 or
/// F32 — anything else is
/// [`EngineError::UnsupportedTensorType`] naming the tensor)
/// and dimensions (mismatches are
/// [`EngineError::InvalidShape`]).
///
/// # Errors
///
/// See above; every error names the missing key, tensor, or
/// offending dimension and what a complete model file needs.
pub fn validate_llama_model(file: &GgufFile, info: &ModelInfo) -> Result<LlamaDims, EngineError> {
    ArchitectureRegistry::builtin().validate(info)?;

    let missing = |key: &str| EngineError::InvalidConfig {
        reason: format!(
            "architecture 'llama' requires metadata key '{key}', but it is missing from this \
            model: add '{key}' to the model file's metadata, or use a complete model file"
        ),
    };
    let hidden = info
        .embedding_length
        .ok_or_else(|| missing("llama.embedding_length"))? as usize;
    let layers = info
        .block_count
        .ok_or_else(|| missing("llama.block_count"))? as usize;
    let feed_forward = info
        .feed_forward_length
        .ok_or_else(|| missing("llama.feed_forward_length"))? as usize;
    let heads = info
        .attention_head_count
        .ok_or_else(|| missing("llama.attention.head_count"))? as usize;
    let kv_heads = info
        .attention_head_count_kv
        .ok_or_else(|| missing("llama.attention.head_count_kv"))? as usize;
    let vocab = info.vocab_size.ok_or_else(|| missing("llama.vocab_size"))? as usize;
    let context_length = info
        .context_length
        .ok_or_else(|| missing("llama.context_length"))? as usize;

    if !hidden.is_multiple_of(heads) {
        return Err(EngineError::InvalidConfig {
            reason: format!(
                "llama.embedding_length ({hidden}) is not divisible by \
                llama.attention.head_count ({heads}): head_dim = hidden / heads must be a whole \
                number; use a model file with consistent dimensions"
            ),
        });
    }
    let head_dim = hidden / heads;
    if !heads.is_multiple_of(kv_heads) {
        return Err(EngineError::InvalidConfig {
            reason: format!(
                "llama.attention.head_count ({heads}) is not divisible by \
                llama.attention.head_count_kv ({kv_heads}): every KV head must serve the same \
                number of query heads (GQA grouping); use a model file with consistent dimensions"
            ),
        });
    }
    let Some(kv_dim) = kv_heads.checked_mul(head_dim) else {
        return Err(EngineError::InvalidConfig {
            reason: format!(
                "kv_heads ({kv_heads}) * head_dim ({head_dim}) overflows: the model dimensions \
                are not usable; use a model file with sane dimensions"
            ),
        });
    };
    let dims = LlamaDims {
        hidden,
        layers,
        feed_forward,
        heads,
        kv_heads,
        head_dim,
        kv_dim,
        vocab,
        context_length,
    };

    // Full tensor inventory: per-layer tensors, then the three
    // file-level tensors. Each entry is validated for presence,
    // dtype, and dimensions below.
    let mut expected: Vec<(String, Vec<u64>)> = Vec::with_capacity(layers * 9 + 3);
    for layer in 0..layers {
        for (suffix, cols, rows) in layer_suffixes(&dims) {
            expected.push((format!("blk.{layer}.{suffix}"), expected_dims(cols, rows)));
        }
    }
    expected.push((
        "token_embd.weight".to_string(),
        expected_dims(hidden, vocab),
    ));
    expected.push(("output_norm.weight".to_string(), expected_dims(hidden, 0)));
    expected.push(("output.weight".to_string(), expected_dims(hidden, vocab)));

    for (name, want_dims) in &expected {
        let Some(tensor) = file.tensor(name) else {
            return Err(EngineError::InvalidConfig {
                reason: format!(
                    "architecture 'llama' requires tensor '{name}', but it is missing from this \
                    model: add the missing tensor to the model file, or use a complete model file"
                ),
            });
        };
        if supported_dtype(tensor.dtype).is_none() {
            return Err(EngineError::UnsupportedTensorType {
                dtype: format!("{:?}", tensor.dtype),
                what: format!("tensor '{name}'"),
                detail: "only Q8_0, Q4_0 and F32 weight tensors are supported by this build: \
                    re-quantize the model to Q8_0 or Q4_0 (norms to F32), or wait for a later \
                    milestone to add support for this tensor type"
                    .to_string(),
            });
        }
        if tensor.dimensions != *want_dims {
            return Err(EngineError::InvalidShape {
                what: name.clone(),
                shape: tensor.dimensions.iter().map(|d| *d as usize).collect(),
                reason: format!(
                    "tensor '{name}' must have GGUF dimensions {want_dims:?} \
                    ([in_features, out_features]) for this model, but the file stores \
                    {:?}: use a model file whose tensor shapes match its metadata",
                    tensor.dimensions
                ),
            });
        }
    }
    Ok(dims)
}

/// Pre-allocated per-session scratch buffers.
///
/// All intermediate activations live here and are reused across
/// positions — a forward step allocates no large buffers.
/// `k_gather` / `v_gather` hold one head's K/V rows for
/// positions `0..=pos` (capacity `max_seq * head_dim`).
#[derive(Debug)]
struct Scratch {
    /// Current hidden state.
    x: Vec<f32>,
    /// RMSNorm output.
    normed: Vec<f32>,
    /// Q projection (all heads).
    q: Vec<f32>,
    /// K projection (all KV heads).
    k: Vec<f32>,
    /// V projection (all KV heads).
    v: Vec<f32>,
    /// Concatenated per-head attention outputs.
    attn_concat: Vec<f32>,
    /// Attention-output / FFN-down projection output.
    proj: Vec<f32>,
    /// FFN gate projection.
    gate: Vec<f32>,
    /// FFN up projection.
    up: Vec<f32>,
    /// `silu(gate)` (before multiplying by `up`).
    swiglu: Vec<f32>,
    /// Dequantized norm weight (one norm at a time).
    norm_w: Vec<f32>,
    /// One-row dequantization scratch for quantized GEMV.
    gemv_scratch: Vec<f32>,
    /// Gathered K rows for one head, positions `0..=pos`.
    k_gather: Vec<f32>,
    /// Gathered V rows for one head, positions `0..=pos`.
    v_gather: Vec<f32>,
    /// All-zero head vector used as the dummy partner when
    /// applying RoPE to Q or K alone (rotating zeros is a
    /// no-op, so the dummy is never read back).
    rope_dummy: Vec<f32>,
}

impl Scratch {
    fn new(dims: &LlamaDims, max_seq_len: usize) -> Self {
        let gather = max_seq_len.saturating_mul(dims.head_dim);
        Self {
            x: vec![0.0; dims.hidden],
            normed: vec![0.0; dims.hidden],
            q: vec![0.0; dims.hidden],
            k: vec![0.0; dims.kv_dim],
            v: vec![0.0; dims.kv_dim],
            attn_concat: vec![0.0; dims.hidden],
            proj: vec![0.0; dims.hidden],
            gate: vec![0.0; dims.feed_forward],
            up: vec![0.0; dims.feed_forward],
            swiglu: vec![0.0; dims.feed_forward],
            norm_w: vec![0.0; dims.hidden],
            gemv_scratch: vec![0.0; dims.feed_forward.max(dims.hidden)],
            k_gather: vec![0.0; gather],
            v_gather: vec![0.0; gather],
            rope_dummy: vec![0.0; dims.head_dim],
        }
    }
}

/// A loaded Llama model: memory-mapped GGUF weights plus the
/// validated dimensions. Weights stay in the mmap for the
/// model's lifetime and are accessed as byte slices; no
/// whole-tensor F32 copy is ever made.
#[derive(Debug)]
pub struct LlamaModel {
    /// The mmap stays alive here so every weight slice derived
    /// from it stays valid.
    mapped: MappedFile,
    gguf: GgufFile,
    info: ModelInfo,
    dims: LlamaDims,
    /// Name -> directory entry, for O(1) tensor lookup.
    tensors: HashMap<String, TensorInfo>,
    max_seq_len: usize,
    rms_eps: f32,
    rope_theta: f32,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    /// Kernel registry + usable feature set, detected once at
    /// load. The forward pass dispatches RMSNorm through this
    /// registry, so the norm runs AVX2 on a machine whose
    /// usable features include `avx2` and scalar otherwise —
    /// without re-detecting hardware per token. (GEMV dispatch
    /// lives in `rci-quant` and is decided the same way.)
    registry: Registry,
    features: FeatureSet,
}

impl LlamaModel {
    /// Load a Llama model from a GGUF file.
    ///
    /// Memory-maps the file, parses it with `rci-gguf`
    /// (untrusted input: bounded validation, explicit errors),
    /// extracts and validates the model metadata and full
    /// tensor inventory, and checks `config.max_seq_len`
    /// against the file's context length.
    ///
    /// # Errors
    ///
    /// [`EngineError::ExecutionFailed`] when the file cannot be
    /// mapped or parsed; [`EngineError::UnsupportedArchitecture`]
    /// / [`EngineError::InvalidConfig`] /
    /// [`EngineError::UnsupportedTensorType`] /
    /// [`EngineError::InvalidShape`] from validation (see
    /// [`validate_llama_model`]).
    pub fn load(path: &Path, config: LlamaConfig) -> Result<Self, EngineError> {
        let mapped = MappedFile::open(path).map_err(|e| EngineError::ExecutionFailed {
            op: "LlamaModel::load".to_string(),
            reason: format!("cannot memory-map model file '{}': {e}", path.display()),
        })?;
        let gguf = rci_gguf::parse(mapped.as_bytes()).map_err(|e| match e {
            rci_gguf::GgufError::UnsupportedVersion(version) => {
                EngineError::UnsupportedGgufVersion { version }
            }
            other => EngineError::ExecutionFailed {
                op: "LlamaModel::load".to_string(),
                reason: format!("GGUF parse failed for '{}': {other}", path.display()),
            },
        })?;
        let info = ModelMetadata::from_gguf(&gguf)?;
        let dims = validate_llama_model(&gguf, &info)?;

        if config.max_seq_len == 0 || config.max_seq_len > dims.context_length {
            return Err(EngineError::InvalidConfig {
                reason: format!(
                    "max_seq_len must be between 1 and the model's context_length \
                    ({}), but got {}: pass a LlamaConfig with a max_seq_len in that range",
                    dims.context_length, config.max_seq_len
                ),
            });
        }

        let mut tensors = HashMap::with_capacity(gguf.tensors.len());
        for tensor in &gguf.tensors {
            // The parser already validated every tensor range
            // against the file length; re-check against the
            // mapping in case the file changed under us.
            let (_start, end) = gguf.tensor_range(tensor);
            if end > mapped.len() as u64 {
                return Err(EngineError::ExecutionFailed {
                    op: "LlamaModel::load".to_string(),
                    reason: format!(
                        "tensor '{}' data ends at byte {end}, past the mapped file length {}: \
                        the model file changed while loading; reload from a stable file",
                        tensor.name,
                        mapped.len()
                    ),
                });
            }
            tensors.insert(tensor.name.clone(), tensor.clone());
        }

        let rms_eps = info.layer_norm_rms_epsilon.unwrap_or(DEFAULT_RMS_NORM_EPS);
        let rope_theta = info.rope_freq_base.unwrap_or(DEFAULT_ROPE_FREQ_BASE);
        let bos_token_id = info.bos_token_id;
        let eos_token_id = info.eos_token_id;
        // Detect the usable features once, at load: the registry
        // selects the RMSNorm backend for the whole model
        // lifetime from this set (AVX2 on this machine).
        let features = FeatureSet::detect();
        let registry = Registry::default_registry();

        Ok(Self {
            mapped,
            gguf,
            info,
            dims,
            tensors,
            max_seq_len: config.max_seq_len,
            rms_eps,
            rope_theta,
            bos_token_id,
            eos_token_id,
            registry,
            features,
        })
    }

    /// Create a session for generating from this model.
    ///
    /// # Errors
    ///
    /// [`EngineError::InvalidShape`] when the KV cache
    /// dimensions are unusable (cannot happen for a validated
    /// model — dimensions are all non-zero by construction).
    pub fn create_session(&self) -> Result<LlamaSession<'_>, EngineError> {
        let cache = KvCache::new(
            self.dims.layers,
            self.max_seq_len,
            self.dims.kv_heads,
            self.dims.head_dim,
        )?;
        Ok(LlamaSession {
            model: self,
            cache,
            position: 0,
            logits: vec![0.0; self.dims.vocab],
            scratch: Scratch::new(&self.dims, self.max_seq_len),
        })
    }

    /// The extracted model metadata.
    #[must_use]
    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    /// Hidden size.
    #[must_use]
    pub fn hidden_size(&self) -> usize {
        self.dims.hidden
    }

    /// Layer count.
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.dims.layers
    }

    /// Feed-forward size.
    #[must_use]
    pub fn feed_forward_length(&self) -> usize {
        self.dims.feed_forward
    }

    /// Attention head count.
    #[must_use]
    pub fn attention_head_count(&self) -> usize {
        self.dims.heads
    }

    /// KV head count.
    #[must_use]
    pub fn kv_head_count(&self) -> usize {
        self.dims.kv_heads
    }

    /// Per-head dimension.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.dims.head_dim
    }

    /// Vocabulary size.
    #[must_use]
    pub fn vocab_size(&self) -> u32 {
        self.dims.vocab as u32
    }

    /// Context length from the file.
    #[must_use]
    pub fn context_length(&self) -> usize {
        self.dims.context_length
    }

    /// Maximum sequence length sessions of this model use.
    #[must_use]
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// RMSNorm epsilon actually used (file value or default).
    #[must_use]
    pub fn rms_eps(&self) -> f32 {
        self.rms_eps
    }

    /// RoPE frequency base actually used (file value or default).
    #[must_use]
    pub fn rope_theta(&self) -> f32 {
        self.rope_theta
    }

    /// The kernel selection report for the feature set
    /// detected at load: for every operation, which backend the
    /// registry selected (AVX2 RMSNorm on this machine) and why
    /// the others were not. Exposed so runs can record which
    /// kernels actually ran — never inferred from build flags.
    #[must_use]
    pub fn dispatch_report(&self) -> SelectionReport {
        self.registry.report(&self.features)
    }

    /// BOS token id from the file, if present.
    #[must_use]
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    /// EOS token id from the file, if present.
    #[must_use]
    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    /// Byte slice of a validated weight tensor's data in the mmap.
    fn weight_bytes(&self, name: &str) -> Result<&[u8], EngineError> {
        let tensor = self
            .tensors
            .get(name)
            .ok_or_else(|| EngineError::ExecutionFailed {
                op: "LlamaModel::weight_bytes".to_string(),
                reason: format!(
                    "tensor '{name}' is not in the loaded model: the model passed validation, so \
                this is an internal error; reload the model"
                ),
            })?;
        let (start, end) = self.gguf.tensor_range(tensor);
        let bytes = self.mapped.as_bytes();
        let (start, end) = (start as usize, end as usize);
        bytes
            .get(start..end)
            .ok_or_else(|| EngineError::ExecutionFailed {
                op: "LlamaModel::weight_bytes".to_string(),
                reason: format!(
                    "tensor '{name}' byte range {start}..{end} is outside the mapped file \
                ({} bytes): the model file changed while loaded; reload from a stable file",
                    bytes.len()
                ),
            })
    }

    /// Dtype of a validated weight tensor, as the quant kernels
    /// see it.
    fn weight_dtype(&self, name: &str) -> Result<DType, EngineError> {
        let tensor = self
            .tensors
            .get(name)
            .ok_or_else(|| EngineError::ExecutionFailed {
                op: "LlamaModel::weight_dtype".to_string(),
                reason: format!("tensor '{name}' is not in the loaded model"),
            })?;
        supported_dtype(tensor.dtype).ok_or_else(|| EngineError::UnsupportedTensorType {
            dtype: format!("{:?}", tensor.dtype),
            what: format!("tensor '{name}'"),
            detail: "only Q8_0, Q4_0 and F32 weight tensors are supported by this build"
                .to_string(),
        })
    }

    /// `y = W x` for a validated weight tensor in ggml layout.
    fn gemv(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        x: &[f32],
        y: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), EngineError> {
        let dtype = self.weight_dtype(name)?;
        let bytes = self.weight_bytes(name)?;
        quantized_gemv(dtype, bytes, rows, cols, x, y, scratch).map_err(|e| {
            EngineError::ExecutionFailed {
                op: format!("quantized_gemv on tensor '{name}'"),
                reason: e.to_string(),
            }
        })
    }

    /// Dequantize a whole (norm/embedding-column) tensor slice
    /// into `out`.
    fn dequant_into(&self, name: &str, data: &[u8], out: &mut [f32]) -> Result<(), EngineError> {
        let dtype = self.weight_dtype(name)?;
        dequantize(dtype, data, out).map_err(|e| EngineError::ExecutionFailed {
            op: format!("dequantize tensor '{name}'"),
            reason: e.to_string(),
        })
    }

    /// Dequantize a norm weight tensor into `out`.
    fn norm_weight(&self, name: &str, out: &mut [f32]) -> Result<(), EngineError> {
        let bytes = self.weight_bytes(name)?;
        self.dequant_into(name, bytes, out)
    }

    /// Embedding lookup: dequantize column `token` of
    /// `token_embd.weight` into `out` (length `hidden`).
    fn embed(&self, token: u32, out: &mut [f32]) -> Result<(), EngineError> {
        let dtype = self.weight_dtype("token_embd.weight")?;
        let Some(rb) = row_bytes(dtype, self.dims.hidden) else {
            return Err(EngineError::ExecutionFailed {
                op: "LlamaModel::embed".to_string(),
                reason: format!(
                    "cannot compute the encoded row size for token_embd.weight \
                    (dtype {dtype:?}, hidden {}): the model dimensions are not usable",
                    self.dims.hidden
                ),
            });
        };
        let bytes = self.weight_bytes("token_embd.weight")?;
        let start =
            (token as usize)
                .checked_mul(rb)
                .ok_or_else(|| EngineError::ExecutionFailed {
                    op: "LlamaModel::embed".to_string(),
                    reason: format!("token id {token} overflows the embedding offset computation"),
                })?;
        let column = bytes.get(start..start.saturating_add(rb)).ok_or_else(|| {
            EngineError::ExecutionFailed {
                op: "LlamaModel::embed".to_string(),
                reason: format!(
                    "token id {token} is outside token_embd.weight ({} bytes): the model file \
                    is inconsistent with its vocabulary size",
                    bytes.len()
                ),
            }
        })?;
        self.dequant_into("token_embd.weight", column, out)
    }

    /// One forward step: run `token` at `session.position`,
    /// appending its K/V to every layer's cache and leaving the
    /// logits for this position in `session.logits`.
    ///
    /// F32 activations throughout; the scalar paths are the
    /// correctness oracles, but RMSNorm runs through the
    /// registry dispatch and GEMV through `rci-quant`'s AVX2
    /// dispatch on a machine with usable AVX2/FMA (see the
    /// module docs). No large buffer is allocated here: every
    /// intermediate lives in `session.scratch`.
    fn forward(&self, session: &mut LlamaSession<'_>, token: u32) -> Result<(), EngineError> {
        let pos = session.position;
        let dims = self.dims;
        let hd = dims.head_dim;
        let group = dims.heads / dims.kv_heads;
        let eps = self.rms_eps;
        let theta = self.rope_theta;

        // Embedding lookup into the hidden state.
        self.embed(token, &mut session.scratch.x)?;

        for layer in 0..dims.layers {
            let prefix = format!("blk.{layer}");

            // RMSNorm(x, attn_norm) -> normed.
            self.norm_weight(
                &format!("{prefix}.attn_norm.weight"),
                &mut session.scratch.norm_w,
            )?;
            {
                let s = &mut session.scratch;
                self.registry
                    .rmsnorm(&s.x, Some(&s.norm_w), eps, &mut s.normed, &self.features)
                    .map_err(|e| EngineError::ExecutionFailed {
                        op: format!("rmsnorm {prefix}.attn_norm"),
                        reason: e.to_string(),
                    })?;
            }

            // QKV projections.
            {
                let s = &mut session.scratch;
                self.gemv(
                    &format!("{prefix}.attn_q.weight"),
                    dims.hidden,
                    dims.hidden,
                    &s.normed,
                    &mut s.q,
                    &mut s.gemv_scratch,
                )?;
            }
            {
                let s = &mut session.scratch;
                self.gemv(
                    &format!("{prefix}.attn_k.weight"),
                    dims.kv_dim,
                    dims.hidden,
                    &s.normed,
                    &mut s.k,
                    &mut s.gemv_scratch,
                )?;
            }
            {
                let s = &mut session.scratch;
                self.gemv(
                    &format!("{prefix}.attn_v.weight"),
                    dims.kv_dim,
                    dims.hidden,
                    &s.normed,
                    &mut s.v,
                    &mut s.gemv_scratch,
                )?;
            }

            // RoPE per head, each head exactly once.
            // `apply_rope` rotates a (q, k) pair, so Q heads
            // and K heads are rotated against the all-zero
            // dummy vector — rotating zeros is a no-op, which
            // keeps each head rotated exactly once (a K head is
            // shared by `group` Q heads and must not be rotated
            // once per Q head).
            for h in 0..dims.heads {
                let (q_head, dummy) = split_q_dummy(&mut session.scratch, h, hd);
                apply_rope(q_head, dummy, pos, theta, hd).map_err(|e| {
                    EngineError::ExecutionFailed {
                        op: format!("apply_rope Q head {h} position {pos}"),
                        reason: e.to_string(),
                    }
                })?;
            }
            for h in 0..dims.kv_heads {
                let (dummy, k_head) = split_dummy_k(&mut session.scratch, h, hd);
                apply_rope(dummy, k_head, pos, theta, hd).map_err(|e| {
                    EngineError::ExecutionFailed {
                        op: format!("apply_rope K head {h} position {pos}"),
                        reason: e.to_string(),
                    }
                })?;
            }

            // Append K/V for this layer at this position.
            session
                .cache
                .append(layer, pos, &session.scratch.k, &session.scratch.v)
                .map_err(|e| EngineError::ExecutionFailed {
                    op: format!("KvCache::append layer {layer} position {pos}"),
                    reason: e.to_string(),
                })?;

            // GQA attention, one Q head at a time.
            for h in 0..dims.heads {
                let kv_head = h / group;
                for p in 0..=pos {
                    let k_row = session.cache.k_row(layer, p, kv_head).ok_or_else(|| {
                        EngineError::ExecutionFailed {
                            op: format!("KvCache::k_row layer {layer} position {p}"),
                            reason: "cached K row is missing for an appended position".to_string(),
                        }
                    })?;
                    session.scratch.k_gather[p * hd..(p + 1) * hd].copy_from_slice(k_row);
                    let v_row = session.cache.v_row(layer, p, kv_head).ok_or_else(|| {
                        EngineError::ExecutionFailed {
                            op: format!("KvCache::v_row layer {layer} position {p}"),
                            reason: "cached V row is missing for an appended position".to_string(),
                        }
                    })?;
                    session.scratch.v_gather[p * hd..(p + 1) * hd].copy_from_slice(v_row);
                }
                {
                    let s = &mut session.scratch;
                    attend(
                        &s.q[h * hd..(h + 1) * hd],
                        &s.k_gather[..(pos + 1) * hd],
                        &s.v_gather[..(pos + 1) * hd],
                        pos + 1,
                        hd,
                        &mut s.attn_concat[h * hd..(h + 1) * hd],
                    )
                    .map_err(|e| EngineError::ExecutionFailed {
                        op: format!("attend layer {layer} head {h}"),
                        reason: e.to_string(),
                    })?;
                }
            }

            // Output projection + residual.
            {
                let s = &mut session.scratch;
                self.gemv(
                    &format!("{prefix}.attn_output.weight"),
                    dims.hidden,
                    dims.hidden,
                    &s.attn_concat,
                    &mut s.proj,
                    &mut s.gemv_scratch,
                )?;
            }
            {
                let s = &mut session.scratch;
                add_in_place(&mut s.x, &s.proj).map_err(|e| EngineError::ExecutionFailed {
                    op: format!("residual add layer {layer} (attention)"),
                    reason: e.to_string(),
                })?;
            }

            // RMSNorm(x, ffn_norm) -> normed.
            self.norm_weight(
                &format!("{prefix}.ffn_norm.weight"),
                &mut session.scratch.norm_w,
            )?;
            {
                let s = &mut session.scratch;
                self.registry
                    .rmsnorm(&s.x, Some(&s.norm_w), eps, &mut s.normed, &self.features)
                    .map_err(|e| EngineError::ExecutionFailed {
                        op: format!("rmsnorm {prefix}.ffn_norm"),
                        reason: e.to_string(),
                    })?;
            }

            // Gate/up projections, SwiGLU, down projection.
            {
                let s = &mut session.scratch;
                self.gemv(
                    &format!("{prefix}.ffn_gate.weight"),
                    dims.feed_forward,
                    dims.hidden,
                    &s.normed,
                    &mut s.gate,
                    &mut s.gemv_scratch,
                )?;
            }
            {
                let s = &mut session.scratch;
                self.gemv(
                    &format!("{prefix}.ffn_up.weight"),
                    dims.feed_forward,
                    dims.hidden,
                    &s.normed,
                    &mut s.up,
                    &mut s.gemv_scratch,
                )?;
            }
            {
                let s = &mut session.scratch;
                silu(&s.gate, &mut s.swiglu).map_err(|e| EngineError::ExecutionFailed {
                    op: format!("silu layer {layer}"),
                    reason: e.to_string(),
                })?;
            }
            {
                let s = &mut session.scratch;
                mul(&s.swiglu, &s.up, &mut s.gate).map_err(|e| EngineError::ExecutionFailed {
                    op: format!("SwiGLU multiply layer {layer}"),
                    reason: e.to_string(),
                })?;
            }
            {
                let s = &mut session.scratch;
                self.gemv(
                    &format!("{prefix}.ffn_down.weight"),
                    dims.hidden,
                    dims.feed_forward,
                    &s.gate,
                    &mut s.proj,
                    &mut s.gemv_scratch,
                )?;
            }
            {
                let s = &mut session.scratch;
                add_in_place(&mut s.x, &s.proj).map_err(|e| EngineError::ExecutionFailed {
                    op: format!("residual add layer {layer} (feed-forward)"),
                    reason: e.to_string(),
                })?;
            }
        }

        // Final RMSNorm + logits via output.weight.
        self.norm_weight("output_norm.weight", &mut session.scratch.norm_w)?;
        {
            let s = &mut session.scratch;
            self.registry
                .rmsnorm(&s.x, Some(&s.norm_w), eps, &mut s.normed, &self.features)
                .map_err(|e| EngineError::ExecutionFailed {
                    op: "rmsnorm output_norm".to_string(),
                    reason: e.to_string(),
                })?;
        }
        {
            let s = &mut session.scratch;
            self.gemv(
                "output.weight",
                dims.vocab,
                dims.hidden,
                &s.normed,
                &mut session.logits,
                &mut s.gemv_scratch,
            )?;
        }
        Ok(())
    }
}

/// Split out Q head `h` and the RoPE dummy as two disjoint
/// mutable slices of the scratch buffers.
fn split_q_dummy(scratch: &mut Scratch, h: usize, hd: usize) -> (&mut [f32], &mut [f32]) {
    let Scratch { q, rope_dummy, .. } = scratch;
    (&mut q[h * hd..(h + 1) * hd], &mut rope_dummy[..])
}

/// Split out the RoPE dummy and K head `h` as two disjoint
/// mutable slices of the scratch buffers.
fn split_dummy_k(scratch: &mut Scratch, h: usize, hd: usize) -> (&mut [f32], &mut [f32]) {
    let Scratch { k, rope_dummy, .. } = scratch;
    (&mut rope_dummy[..], &mut k[h * hd..(h + 1) * hd])
}

/// Greedy argmax: the first index holding the maximum logit
/// (ties resolve to the lowest id, deterministically).
fn argmax(logits: &[f32]) -> u32 {
    let mut best_id = 0_u32;
    let mut best = f32::NEG_INFINITY;
    for (id, &value) in logits.iter().enumerate() {
        if value > best {
            best = value;
            best_id = id as u32;
        }
    }
    best_id
}

/// One inference session: the KV cache, current position, last
/// logits, and reused scratch buffers for a single sequence.
///
/// A session borrows its model for its whole lifetime. It is
/// driven from a single thread.
#[derive(Debug)]
pub struct LlamaSession<'a> {
    model: &'a LlamaModel,
    cache: KvCache,
    position: usize,
    /// Logits of the most recent forward step.
    logits: Vec<f32>,
    scratch: Scratch,
}

impl<'a> LlamaSession<'a> {
    /// Run the forward pass for each token in order, appending
    /// each token's K/V at its position. Returns the logits of
    /// the last position.
    ///
    /// # Errors
    ///
    /// [`InferenceError::InvalidInput`] for an empty prompt, a
    /// token id `>= vocab`, or a prompt that would run past
    /// `max_seq_len`; [`InferenceError::Engine`] when a forward
    /// step fails (the session is then partially advanced —
    /// call [`reset`](Self::reset) before reusing it).
    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<PrefillResult, InferenceError> {
        if tokens.is_empty() {
            return Err(InferenceError::InvalidInput {
                reason: "prefill_tokens requires a non-empty prompt: pass at least one token id"
                    .to_string(),
            });
        }
        let vocab = self.model.dims.vocab as u32;
        for &token in tokens {
            if token >= vocab {
                return Err(InferenceError::InvalidInput {
                    reason: format!(
                        "token id {token} is out of range: this model has vocab_size {vocab}, \
                        so token ids must be below {vocab}"
                    ),
                });
            }
        }
        if self.position + tokens.len() > self.model.max_seq_len {
            return Err(InferenceError::InvalidInput {
                reason: format!(
                    "prefill of {} tokens at position {} would exceed max_seq_len {}: reset the \
                    session or use a model loaded with a larger max_seq_len",
                    tokens.len(),
                    self.position,
                    self.model.max_seq_len
                ),
            });
        }
        for &token in tokens {
            let model = self.model;
            model.forward(self, token)?;
            self.position += 1;
        }
        Ok(PrefillResult {
            logits: self.logits.clone(),
            tokens_processed: tokens.len(),
        })
    }

    /// Greedy-generate tokens from the last prefilled logits.
    ///
    /// Requires a prior prefill (there must be logits to sample
    /// from). Each sampled token is run through one forward
    /// step at the current position, so generation continues
    /// the same sequence. Stops at EOS (when `stop_on_eos` and
    /// the model has an EOS id — the EOS id itself is not
    /// emitted), at `max_new_tokens`, or when the context is
    /// full.
    ///
    /// # Errors
    ///
    /// [`InferenceError::InvalidInput`] when called before any
    /// prefill; [`InferenceError::Engine`] when a forward step
    /// fails (the session is then partially advanced — call
    /// [`reset`](Self::reset) before reusing it).
    pub fn generate(
        &mut self,
        config: GenerationConfig,
    ) -> Result<GenerationResult, InferenceError> {
        if self.position == 0 {
            return Err(InferenceError::InvalidInput {
                reason: "generate requires a prior prefill: prefill at least one token before \
                    generating, so there are logits to sample from"
                    .to_string(),
            });
        }
        let mut tokens = Vec::with_capacity(config.max_new_tokens);
        let mut stopped_on_eos = false;
        for _ in 0..config.max_new_tokens {
            let next = argmax(&self.logits);
            if config.stop_on_eos && self.model.eos_token_id == Some(next) {
                stopped_on_eos = true;
                break;
            }
            tokens.push(next);
            if self.position >= self.model.max_seq_len {
                break;
            }
            let model = self.model;
            model.forward(self, next)?;
            self.position += 1;
        }
        Ok(GenerationResult {
            generated: tokens.len(),
            tokens,
            stopped_on_eos,
        })
    }

    /// Clear the KV cache and restart the sequence at
    /// position 0. Logits are zeroed too.
    pub fn reset(&mut self) {
        self.cache.reset();
        self.position = 0;
        self.logits.fill(0.0);
    }

    /// Current position: the index the next token will occupy
    /// (also the number of tokens appended so far).
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }

    /// Vocabulary size of the model.
    #[must_use]
    pub fn vocab_size(&self) -> u32 {
        self.model.dims.vocab as u32
    }

    /// Number of positions filled in one layer's KV cache
    /// (0 after reset; exposed for tests and debugging).
    #[must_use]
    pub fn cache_positions(&self, layer: usize) -> usize {
        self.cache.positions(layer)
    }

    /// Logits of the most recent forward step, if any token
    /// has been processed.
    #[must_use]
    pub fn last_logits(&self) -> Option<&[f32]> {
        if self.position == 0 {
            None
        } else {
            Some(&self.logits)
        }
    }
}
