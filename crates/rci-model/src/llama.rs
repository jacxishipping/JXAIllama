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

use rci_attention::{OnlineSoftmax, PagedKvCache, apply_rope, attend, attend_blocked_into};
use rci_core::{EngineError, InferenceError};
use rci_gguf::{GgufFile, GgufType, TensorInfo};
use rci_kernels::{
    FeatureSet, GemmDims, Registry, SelectionReport, add_in_place, gemm, gemv, silu_mul,
};
use rci_memory::KV_BLOCK_POSITIONS;
use rci_memory::MappedFile;
use rci_quant::{QuantGemmArgs, dequantize, quantized_gemm, quantized_gemv, row_bytes};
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
    /// F32-reference compute mode (M4, evaluation only).
    ///
    /// When `true`, every quantized GEMV dequantizes one
    /// weight row at a time into scratch and runs the F32
    /// kernel instead of the fused quantized path — same
    /// weights, same model, no full-model F32 expansion.
    /// The logits differ from the quantized path only by
    /// accumulation rounding, so the mode exists to measure
    /// that difference (perplexity evaluation). It is
    /// slower and must not be used for serving.
    pub reference_f32: bool,
    /// Preload the model file into the page cache at load
    /// time (M6 Slice 2).
    ///
    /// When `true`, the whole file is faulted in with
    /// `madvise(WILLNEED)` / read-ahead before load returns,
    /// so the first prefill does not pay disk reads. When
    /// `false` (the default), pages fault in on first use.
    /// Preload costs load time and resident memory up
    /// front; it changes no result, only timing.
    pub preload: bool,
}

impl Default for LlamaConfig {
    fn default() -> Self {
        Self {
            max_seq_len: 2048,
            reference_f32: false,
            preload: false,
        }
    }
}

impl LlamaConfig {
    /// A config with the given maximum sequence length.
    #[must_use]
    pub fn with_max_seq_len(max_seq_len: usize) -> Self {
        Self {
            max_seq_len,
            ..Self::default()
        }
    }

    /// A config with F32-reference compute mode enabled or
    /// disabled (evaluation only, see the field docs).
    /// Constructor-style, like [`with_max_seq_len`](Self::with_max_seq_len):
    /// other fields take their defaults.
    #[must_use]
    pub fn with_reference_f32(reference_f32: bool) -> Self {
        Self {
            reference_f32,
            ..Self::default()
        }
    }

    /// A config with file preloading enabled or disabled
    /// (see the `preload` field docs). Constructor-style:
    /// other fields take their defaults.
    #[must_use]
    pub fn with_preload(preload: bool) -> Self {
        Self {
            preload,
            ..Self::default()
        }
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
            norm_w: vec![0.0; dims.hidden],
            gemv_scratch: vec![0.0; dims.feed_forward.max(dims.hidden)],
            k_gather: vec![0.0; gather],
            v_gather: vec![0.0; gather],
            rope_dummy: vec![0.0; dims.head_dim],
        }
    }
}

/// Batched-prefill activations (M5 Slice 2): one buffer per
/// activation, sized to the actual token count `n` of the
/// call — never to `max_seq_len` — so short prompts stay
/// small and chunked prefill bounds the peak.
///
/// Two layouts are in play. Token-major `(n × dim)`
/// row-major is what RMSNorm, RoPE, attention and the
/// residual use; GEMM layout `(dim × n)` row-major is what
/// `quantized_gemm` consumes and produces. `t_buf` and
/// `qkvt` are the two GEMM-layout workspaces, reused
/// sequentially (never simultaneously live) to keep the
/// footprint down: `normed_t`/`attn_t` share `t_buf`,
/// `q_t`/`k_t`/`v_t`/`proj_t` share `qkvt`.
#[derive(Debug)]
struct BatchScratch {
    /// Hidden states, token-major `(n × hidden)`.
    x: Vec<f32>,
    /// RMSNorm output, token-major `(n × hidden)`.
    normed: Vec<f32>,
    /// GEMM-layout workspace `(hidden × n)`: `normed_t`
    /// then `attn_t`, one at a time.
    t_buf: Vec<f32>,
    /// GEMM-layout workspace `(hidden × n)`: `q_t`, then
    /// `k_t`, then `v_t`, then `proj_t`, one at a time.
    qkvt: Vec<f32>,
    /// Q/K/V token-major `(n × hidden)` / `(n × kv_dim)`.
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    /// Attention output, token-major `(n × hidden)`.
    attn: Vec<f32>,
    /// Output/down projection, token-major `(n × hidden)`.
    proj: Vec<f32>,
    /// FFN gate/up in GEMM layout `(ff × n)`; the down
    /// GEMM consumes `gate_t` (holding `silu(gate) * up`
    /// after the fused SwiGLU) directly, so no transpose
    /// back is needed before it.
    gate_t: Vec<f32>,
    up_t: Vec<f32>,
    /// Dequantized norm weight (one norm at a time).
    norm_w: Vec<f32>,
    /// One-row dequantization scratch for quantized GEMM
    /// (scalar path) / GEMV.
    gemm_scratch: Vec<f32>,
}

impl BatchScratch {
    fn new(dims: &LlamaDims, n: usize) -> Self {
        Self {
            x: vec![0.0; n * dims.hidden],
            normed: vec![0.0; n * dims.hidden],
            t_buf: vec![0.0; dims.hidden * n],
            qkvt: vec![0.0; dims.hidden * n],
            q: vec![0.0; n * dims.hidden],
            k: vec![0.0; n * dims.kv_dim],
            v: vec![0.0; n * dims.kv_dim],
            attn: vec![0.0; n * dims.hidden],
            proj: vec![0.0; n * dims.hidden],
            gate_t: vec![0.0; dims.feed_forward * n],
            up_t: vec![0.0; dims.feed_forward * n],
            norm_w: vec![0.0; dims.hidden],
            gemm_scratch: vec![0.0; dims.feed_forward.max(dims.hidden)],
        }
    }
}

/// Transpose a `(rows × cols)` row-major matrix into
/// `(cols × rows)` row-major `dst`. Pure copy, no
/// allocation; the caller guarantees the lengths.
fn transpose(src: &[f32], rows: usize, cols: usize, dst: &mut [f32]) {
    debug_assert_eq!(src.len(), rows * cols);
    debug_assert_eq!(dst.len(), rows * cols);
    for i in 0..rows {
        for j in 0..cols {
            dst[j * rows + i] = src[i * cols + j];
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
    /// F32-reference compute mode (from [`LlamaConfig`]):
    /// dequantize one weight row at a time and run the F32
    /// kernel, instead of the fused quantized GEMV.
    reference_f32: bool,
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
        let mapped = MappedFile::open_with_preload(path, config.preload).map_err(|e| {
            EngineError::ExecutionFailed {
                op: "LlamaModel::load".to_string(),
                reason: format!("cannot memory-map model file '{}': {e}", path.display()),
            }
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
            reference_f32: config.reference_f32,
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
        // The pool capacity is the worst case: every layer
        // filled to max_seq, K and V. Blocks are allocated
        // lazily, so a short session never touches most of
        // them; the capacity is the admission bound, not an
        // upfront allocation.
        let worst_blocks = self
            .dims
            .layers
            .checked_mul(self.max_seq_len.div_ceil(KV_BLOCK_POSITIONS))
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| EngineError::InvalidShape {
                what: "PagedKvCache".to_string(),
                shape: vec![self.dims.layers, self.max_seq_len],
                reason: "worst-case KV block count overflows usize".to_string(),
            })?;
        let cache = PagedKvCache::new(
            self.dims.layers,
            self.max_seq_len,
            self.dims.kv_heads,
            self.dims.head_dim,
            worst_blocks,
        )?;
        // Admission (M6 Slice 2): the session must fit
        // before it starts allocating. KV is the pool
        // capacity (the worst case); activations are the
        // largest single prefill this session could be
        // asked to do (max_seq tokens). The weights are
        // already mapped, so they are not counted again —
        // but they are reflected in MemAvailable, which
        // the check reads now.
        let kv_bytes = (cache.pool_capacity() as u64)
            .saturating_mul(cache.block_floats() as u64)
            .saturating_mul(4);
        let activation_bytes = self.activation_bytes(self.max_seq_len);
        rci_memory::admit_session(kv_bytes, activation_bytes, rci_memory::SESSION_MARGIN_BYTES)
            .map_err(|e| match e {
                rci_memory::MemoryError::InsufficientMemory {
                    required,
                    available,
                } => EngineError::InsufficientMemory {
                    required,
                    available,
                },
                other => EngineError::ExecutionFailed {
                    op: "LlamaModel::create_session".to_string(),
                    reason: other.to_string(),
                },
            })?;
        Ok(LlamaSession {
            model: self,
            cache,
            position: 0,
            logits: vec![0.0; self.dims.vocab],
            scratch: Scratch::new(&self.dims, self.max_seq_len),
        })
    }

    /// Activation scratch bytes for a prefill of `n`
    /// tokens (M6 Slice 2): the `BatchScratch` buffers
    /// sized to `n` plus the token-path `Scratch` (whose
    /// gather buffers are sized to `n` as well).
    ///
    /// Per token: 7 × hidden (x, normed, t_buf, qkvt, q,
    /// attn, proj) + 2 × kv_dim (k, v) + 2 × feed_forward
    /// (gate_t, up_t); fixed: norm_w + gemm_scratch for
    /// the batch path, and the token path's fixed buffers
    /// plus 2 × n × head_dim of gather space. All
    /// arithmetic saturates — an absurd `n` yields a
    /// huge bound that fails admission instead of
    /// wrapping.
    #[must_use]
    pub fn activation_bytes(&self, n: usize) -> u64 {
        let dims = &self.dims;
        let n = n as u64;
        let hidden = dims.hidden as u64;
        let kv_dim = dims.kv_dim as u64;
        let ff = dims.feed_forward as u64;
        let head_dim = dims.head_dim as u64;
        let batch_per_token = 7u64
            .saturating_mul(hidden)
            .saturating_add(2u64.saturating_mul(kv_dim))
            .saturating_add(2u64.saturating_mul(ff));
        let batch_fixed = hidden.saturating_add(ff.max(hidden));
        let batch = batch_per_token
            .saturating_mul(n)
            .saturating_add(batch_fixed);
        let token_fixed = 5u64
            .saturating_mul(hidden)
            .saturating_add(2u64.saturating_mul(kv_dim))
            .saturating_add(2u64.saturating_mul(ff))
            .saturating_add(ff.max(hidden))
            .saturating_add(head_dim);
        let token = token_fixed.saturating_add(2u64.saturating_mul(n).saturating_mul(head_dim));
        batch.saturating_add(token).saturating_mul(4) // f32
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

    /// Whether this model runs in F32-reference compute mode
    /// ([`LlamaConfig::reference_f32`], evaluation only).
    #[must_use]
    pub fn reference_f32(&self) -> bool {
        self.reference_f32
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
    ///
    /// In F32-reference mode ([`LlamaConfig::reference_f32`])
    /// a quantized weight is dequantized one row at a time
    /// into `scratch` and dotted with the F32 kernel instead
    /// of the fused quantized GEMV — same weights, no
    /// full-model F32 expansion (peak scratch is one row).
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
        if self.reference_f32 && dtype.is_quantized() {
            let Some(rb) = row_bytes(dtype, cols) else {
                return Err(EngineError::ExecutionFailed {
                    op: format!("quantized_gemv on tensor '{name}'"),
                    reason: format!(
                        "cannot compute the encoded row size (dtype {dtype:?}, cols {cols})"
                    ),
                });
            };
            for j in 0..rows {
                let row = &bytes[j * rb..(j + 1) * rb];
                self.dequant_into(name, row, &mut scratch[..cols])?;
                gemv(1, cols, &scratch[..cols], x, &mut y[j..j + 1], 1.0, 0.0).map_err(|e| {
                    EngineError::ExecutionFailed {
                        op: format!("F32 reference gemv on tensor '{name}'"),
                        reason: e.to_string(),
                    }
                })?;
            }
            return Ok(());
        }
        quantized_gemv(dtype, bytes, rows, cols, x, y, scratch).map_err(|e| {
            EngineError::ExecutionFailed {
                op: format!("quantized_gemv on tensor '{name}'"),
                reason: e.to_string(),
            }
        })
    }

    /// Batched matmul for the prefill path (M5 Slice 2):
    /// `Y = W * X`, with `W` a quantized weight tensor
    /// (`rows × cols`), `X` an F32 matrix (`cols × n`,
    /// row-major) and `Y` (`rows × n`, row-major) updated in
    /// place. Mirrors [`Self::gemv`], including the
    /// `reference_f32` branch (one weight row at a time into
    /// scratch, scalar F32 GEMM per row).
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        x: &[f32],
        n: usize,
        y: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), EngineError> {
        let dtype = self.weight_dtype(name)?;
        let bytes = self.weight_bytes(name)?;
        if self.reference_f32 && dtype.is_quantized() {
            let Some(rb) = row_bytes(dtype, cols) else {
                return Err(EngineError::ExecutionFailed {
                    op: format!("quantized_gemm on tensor '{name}'"),
                    reason: format!(
                        "cannot compute the encoded row size (dtype {dtype:?}, cols {cols})"
                    ),
                });
            };
            for j in 0..rows {
                let row = &bytes[j * rb..(j + 1) * rb];
                self.dequant_into(name, row, &mut scratch[..cols])?;
                gemm(
                    GemmDims { m: 1, n, k: cols },
                    &scratch[..cols],
                    x,
                    &mut y[j * n..(j + 1) * n],
                    1.0,
                    0.0,
                )
                .map_err(|e| EngineError::ExecutionFailed {
                    op: format!("F32 reference gemm on tensor '{name}'"),
                    reason: e.to_string(),
                })?;
            }
            return Ok(());
        }
        let mut args = QuantGemmArgs {
            dtype,
            weight: bytes,
            rows,
            cols,
            x,
            n,
            y,
            alpha: 1.0,
            beta: 0.0,
            scratch,
        };
        quantized_gemm(&mut args).map_err(|e| EngineError::ExecutionFailed {
            op: format!("quantized_gemm on tensor '{name}'"),
            reason: e.to_string(),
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
                    op: format!("PagedKvCache::append layer {layer} position {pos}"),
                    reason: e.to_string(),
                })?;

            // GQA attention, one Q head at a time.
            for h in 0..dims.heads {
                let kv_head = h / group;
                for p in 0..=pos {
                    let k_row = session.cache.k_row(layer, p, kv_head).ok_or_else(|| {
                        EngineError::ExecutionFailed {
                            op: format!("PagedKvCache::k_row layer {layer} position {p}"),
                            reason: "cached K row is missing for an appended position".to_string(),
                        }
                    })?;
                    session.scratch.k_gather[p * hd..(p + 1) * hd].copy_from_slice(k_row);
                    let v_row = session.cache.v_row(layer, p, kv_head).ok_or_else(|| {
                        EngineError::ExecutionFailed {
                            op: format!("PagedKvCache::v_row layer {layer} position {p}"),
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
                // Fused SwiGLU gate (M5 Slice 4): one pass,
                // `silu(gate) * up` into `gate`.
                let s = &mut session.scratch;
                silu_mul(&mut s.gate, &s.up).map_err(|e| EngineError::ExecutionFailed {
                    op: format!("SwiGLU layer {layer}"),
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

    /// Batched forward (M5 Slice 2): run `tokens` (length
    /// `n`) at positions `start_pos..start_pos + n`,
    /// appending K/V for every layer and position, leaving
    /// the logits for the last token in `session.logits`.
    ///
    /// The token-by-token [`Self::forward`] is the
    /// correctness oracle: this path must produce the same
    /// logits (within the 1e-2 differential tolerance) and
    /// the same KV cache. It differs only in how the
    /// projections are computed (one quantized GEMM over
    /// the batch instead of one GEMV per token) and in
    /// layout (activations are carried token-major and
    /// transposed to GEMM layout per projection).
    /// Attention still runs per position through `attend`
    /// (the tiled kernel is Slice 4); only the last
    /// position gets an output projection, since generation
    /// needs just those logits.
    fn forward_batch(
        &self,
        session: &mut LlamaSession<'_>,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(), EngineError> {
        let n = tokens.len();
        let dims = self.dims;
        let hd = dims.head_dim;
        let group = dims.heads / dims.kv_heads;
        let eps = self.rms_eps;
        let theta = self.rope_theta;
        let mut b = BatchScratch::new(&dims, n);
        let mut rope_dummy = vec![0.0; hd];

        // Embedding lookup for every token (token-major x).
        for (t, &token) in tokens.iter().enumerate() {
            self.embed(token, &mut b.x[t * dims.hidden..(t + 1) * dims.hidden])?;
        }

        for layer in 0..dims.layers {
            let prefix = format!("blk.{layer}");

            // RMSNorm per row, then transpose for the GEMMs.
            self.norm_weight(&format!("{prefix}.attn_norm.weight"), &mut b.norm_w)?;
            for t in 0..n {
                self.registry
                    .rmsnorm(
                        &b.x[t * dims.hidden..(t + 1) * dims.hidden],
                        Some(&b.norm_w),
                        eps,
                        &mut b.normed[t * dims.hidden..(t + 1) * dims.hidden],
                        &self.features,
                    )
                    .map_err(|e| EngineError::ExecutionFailed {
                        op: format!("rmsnorm {prefix}.attn_norm row {t}"),
                        reason: e.to_string(),
                    })?;
            }
            transpose(&b.normed, n, dims.hidden, &mut b.t_buf);

            // Q/K/V GEMMs, transposed out one at a time
            // (qkvt is reused: each transposed output is
            // consumed before the next GEMM writes it).
            self.gemm(
                &format!("{prefix}.attn_q.weight"),
                dims.hidden,
                dims.hidden,
                &b.t_buf,
                n,
                &mut b.qkvt,
                &mut b.gemm_scratch,
            )?;
            transpose(&b.qkvt, dims.hidden, n, &mut b.q);
            self.gemm(
                &format!("{prefix}.attn_k.weight"),
                dims.kv_dim,
                dims.hidden,
                &b.t_buf,
                n,
                &mut b.qkvt[..dims.kv_dim * n],
                &mut b.gemm_scratch,
            )?;
            transpose(&b.qkvt[..dims.kv_dim * n], dims.kv_dim, n, &mut b.k);
            self.gemm(
                &format!("{prefix}.attn_v.weight"),
                dims.kv_dim,
                dims.hidden,
                &b.t_buf,
                n,
                &mut b.qkvt[..dims.kv_dim * n],
                &mut b.gemm_scratch,
            )?;
            transpose(&b.qkvt[..dims.kv_dim * n], dims.kv_dim, n, &mut b.v);

            // RoPE per position per head, each head exactly
            // once (same dummy-vector trick as `forward`).
            for t in 0..n {
                let pos = start_pos + t;
                for h in 0..dims.heads {
                    let start = t * dims.hidden + h * hd;
                    apply_rope(&mut b.q[start..start + hd], &mut rope_dummy, pos, theta, hd)
                        .map_err(|e| EngineError::ExecutionFailed {
                            op: format!("apply_rope Q layer {layer} position {pos} head {h}"),
                            reason: e.to_string(),
                        })?;
                }
                for h in 0..dims.kv_heads {
                    let start = t * dims.kv_dim + h * hd;
                    apply_rope(&mut rope_dummy, &mut b.k[start..start + hd], pos, theta, hd)
                        .map_err(|e| EngineError::ExecutionFailed {
                            op: format!("apply_rope K layer {layer} position {pos} head {h}"),
                            reason: e.to_string(),
                        })?;
                }
            }

            // Append K/V for every position of this layer.
            for t in 0..n {
                let pos = start_pos + t;
                session
                    .cache
                    .append(
                        layer,
                        pos,
                        &b.k[t * dims.kv_dim..(t + 1) * dims.kv_dim],
                        &b.v[t * dims.kv_dim..(t + 1) * dims.kv_dim],
                    )
                    .map_err(|e| EngineError::ExecutionFailed {
                        op: format!("PagedKvCache::append layer {layer} position {pos}"),
                        reason: e.to_string(),
                    })?;
            }

            // GQA attention, one position and one Q head at a
            // time, tiled online softmax (M5 Slice 4) reading
            // K/V straight from the paged cache: one
            // `OnlineSoftmax` state is resumed across the
            // blocks covering positions `0..=pos`, so there
            // are no gather copies and no score vector beyond
            // one 64-position block. Head `kv_head`'s rows are
            // strided by `kv_heads * head_dim` inside each
            // block.
            let kv_stride = dims.kv_heads * hd;
            for t in 0..n {
                let pos = start_pos + t;
                for h in 0..dims.heads {
                    let kv_head = h / group;
                    let kv_start = kv_head * hd;
                    let mut state = OnlineSoftmax::new(hd);
                    let total = pos + 1;
                    let mut remaining = total;
                    let mut block_idx = 0;
                    while remaining > 0 {
                        // Only the first `total` positions are
                        // causal for this query: a block may
                        // hold positions beyond `pos` (the
                        // whole batch was appended before
                        // attention ran), and those must never
                        // be read.
                        let in_block =
                            (total - block_idx * KV_BLOCK_POSITIONS).min(KV_BLOCK_POSITIONS);
                        if in_block == 0 {
                            return Err(EngineError::ExecutionFailed {
                                op: format!("attend layer {layer} position {pos} head {h}"),
                                reason: format!(
                                    "paged cache has no block {block_idx} for {remaining} remaining positions (internal error)"
                                ),
                            });
                        }
                        let k_block = session.cache.k_block(layer, block_idx).ok_or_else(|| {
                            EngineError::ExecutionFailed {
                                op: format!(
                                    "PagedKvCache::k_block layer {layer} block {block_idx}"
                                ),
                                reason: "cached K block is missing for an appended layer"
                                    .to_string(),
                            }
                        })?;
                        let v_block = session.cache.v_block(layer, block_idx).ok_or_else(|| {
                            EngineError::ExecutionFailed {
                                op: format!(
                                    "PagedKvCache::v_block layer {layer} block {block_idx}"
                                ),
                                reason: "cached V block is missing for an appended layer"
                                    .to_string(),
                            }
                        })?;
                        attend_blocked_into(
                            &b.q[t * dims.hidden + h * hd..t * dims.hidden + (h + 1) * hd],
                            k_block,
                            kv_start,
                            v_block,
                            kv_start,
                            kv_stride,
                            in_block,
                            hd,
                            64,
                            &mut state,
                        )
                        .map_err(|e| EngineError::ExecutionFailed {
                            op: format!("attend layer {layer} position {pos} head {h}"),
                            reason: e.to_string(),
                        })?;
                        remaining -= in_block;
                        block_idx += 1;
                    }
                    state
                        .finish(
                            &mut b.attn[t * dims.hidden + h * hd..t * dims.hidden + (h + 1) * hd],
                        )
                        .map_err(|e| EngineError::ExecutionFailed {
                            op: format!("attend layer {layer} position {pos} head {h}"),
                            reason: e.to_string(),
                        })?;
                }
            }

            // Output projection + residual.
            transpose(&b.attn, n, dims.hidden, &mut b.t_buf);
            self.gemm(
                &format!("{prefix}.attn_output.weight"),
                dims.hidden,
                dims.hidden,
                &b.t_buf,
                n,
                &mut b.qkvt,
                &mut b.gemm_scratch,
            )?;
            transpose(&b.qkvt, dims.hidden, n, &mut b.proj);
            add_in_place(&mut b.x, &b.proj).map_err(|e| EngineError::ExecutionFailed {
                op: format!("residual add layer {layer} (attention)"),
                reason: e.to_string(),
            })?;

            // RMSNorm(x, ffn_norm) -> normed, then transpose.
            self.norm_weight(&format!("{prefix}.ffn_norm.weight"), &mut b.norm_w)?;
            for t in 0..n {
                self.registry
                    .rmsnorm(
                        &b.x[t * dims.hidden..(t + 1) * dims.hidden],
                        Some(&b.norm_w),
                        eps,
                        &mut b.normed[t * dims.hidden..(t + 1) * dims.hidden],
                        &self.features,
                    )
                    .map_err(|e| EngineError::ExecutionFailed {
                        op: format!("rmsnorm {prefix}.ffn_norm row {t}"),
                        reason: e.to_string(),
                    })?;
            }
            transpose(&b.normed, n, dims.hidden, &mut b.t_buf);

            // Gate/up GEMMs (GEMM layout throughout),
            // SwiGLU, down GEMM + residual.
            self.gemm(
                &format!("{prefix}.ffn_gate.weight"),
                dims.feed_forward,
                dims.hidden,
                &b.t_buf,
                n,
                &mut b.gate_t,
                &mut b.gemm_scratch,
            )?;
            self.gemm(
                &format!("{prefix}.ffn_up.weight"),
                dims.feed_forward,
                dims.hidden,
                &b.t_buf,
                n,
                &mut b.up_t,
                &mut b.gemm_scratch,
            )?;
            // Fused SwiGLU gate (M5 Slice 4): one pass,
            // `silu(gate) * up` into `gate_t`.
            silu_mul(&mut b.gate_t, &b.up_t).map_err(|e| EngineError::ExecutionFailed {
                op: format!("SwiGLU layer {layer}"),
                reason: e.to_string(),
            })?;
            self.gemm(
                &format!("{prefix}.ffn_down.weight"),
                dims.hidden,
                dims.feed_forward,
                &b.gate_t,
                n,
                &mut b.qkvt,
                &mut b.gemm_scratch,
            )?;
            transpose(&b.qkvt, dims.hidden, n, &mut b.proj);
            add_in_place(&mut b.x, &b.proj).map_err(|e| EngineError::ExecutionFailed {
                op: format!("residual add layer {layer} (feed-forward)"),
                reason: e.to_string(),
            })?;
        }

        // Final RMSNorm + logits, last position only.
        self.norm_weight("output_norm.weight", &mut b.norm_w)?;
        self.registry
            .rmsnorm(
                &b.x[(n - 1) * dims.hidden..],
                Some(&b.norm_w),
                eps,
                &mut b.normed[..dims.hidden],
                &self.features,
            )
            .map_err(|e| EngineError::ExecutionFailed {
                op: "rmsnorm output_norm".to_string(),
                reason: e.to_string(),
            })?;
        self.gemv(
            "output.weight",
            dims.vocab,
            dims.hidden,
            &b.normed[..dims.hidden],
            &mut session.logits,
            &mut b.gemm_scratch,
        )?;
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

/// Log-probability of `token` under `logits`: log-softmax
/// with the maximum subtracted first, so the exponentials
/// never overflow. Returns a value `<= 0.0`.
fn log_softmax(logits: &[f32], token: u32) -> f32 {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let mut sum = 0.0_f32;
    for &v in logits {
        sum += (v - max).exp();
    }
    let log_token = logits[token as usize] - max;
    log_token - sum.ln()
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
    cache: PagedKvCache,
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
    /// Prefill `tokens` in chunks of at most `chunk_size`
    /// tokens (M5 Slice 5): each chunk is one
    /// [`LlamaSession::prefill_tokens`] call, so the KV
    /// cache accumulates across chunks exactly as it would
    /// for one unchunked prefill, but the per-call
    /// [`BatchScratch`] is sized to the chunk, not the whole
    /// prompt — activation memory is bounded by the chunk
    /// (~104 KB per token for this model, so ~27 MB at 256
    /// tokens). The returned logits are the last chunk's.
    ///
    /// Errors with [`InferenceError::InvalidInput`] when
    /// `chunk_size` is zero, and as `prefill_tokens` does
    /// for an empty prompt, out-of-range tokens, or a
    /// prompt that would run past `max_seq_len`.
    pub fn prefill_chunked(
        &mut self,
        tokens: &[u32],
        chunk_size: usize,
    ) -> Result<PrefillResult, InferenceError> {
        if chunk_size == 0 {
            return Err(InferenceError::InvalidInput {
                reason: "prefill_chunked requires chunk_size >= 1".to_string(),
            });
        }
        // Validates the whole prompt up front (non-empty,
        // in-vocab, fits the remaining context), so a bad
        // chunk size or a too-long prompt fails before any
        // chunk runs.
        self.check_prefill(tokens, "prefill_chunked")?;
        let mut result = None;
        for chunk in tokens.chunks(chunk_size) {
            result = Some(self.prefill_tokens(chunk)?);
        }
        // `check_prefill` rejects empty prompts, so at
        // least one chunk ran.
        Ok(result.expect("non-empty prompt has at least one chunk"))
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<PrefillResult, InferenceError> {
        self.check_prefill(tokens, "prefill_tokens")?;
        // One token goes through the token-by-token forward
        // (also the correctness oracle for the batched path);
        // two or more take the batched GEMM path (M5 Slice 2).
        if tokens.len() == 1 {
            let model = self.model;
            model.forward(self, tokens[0])?;
            self.position += 1;
        } else {
            let model = self.model;
            let start = self.position;
            model.forward_batch(self, tokens, start)?;
            self.position += tokens.len();
        }
        Ok(PrefillResult {
            logits: self.logits.clone(),
            tokens_processed: tokens.len(),
        })
    }

    /// Log-probability of each token in `tokens` (after the
    /// first) under the model: for each position `i`, the
    /// log-probability of `tokens[i + 1]` under the logits
    /// produced after processing `tokens[i]`. Returns
    /// `tokens.len() - 1` values; the session ends fully
    /// prefilled, exactly as after [`prefill_tokens`](Self::prefill_tokens),
    /// so [`generate`](Self::generate) can follow.
    ///
    /// The log-softmax is computed on the fly (max-subtracted
    /// for stability); no `n x vocab` storage is needed.
    /// At least two tokens are required: with one token there
    /// is nothing to score.
    ///
    /// # Errors
    ///
    /// [`InferenceError::InvalidInput`] for fewer than two
    /// tokens, a token id `>= vocab`, or a prompt that would
    /// run past `max_seq_len`; [`InferenceError::Engine`]
    /// when a forward step fails (the session is then
    /// partially advanced — call [`reset`](Self::reset)
    /// before reusing it).
    pub fn token_logprobs(&mut self, tokens: &[u32]) -> Result<Vec<f32>, InferenceError> {
        if tokens.len() < 2 {
            return Err(InferenceError::InvalidInput {
                reason: "token_logprobs requires at least two tokens: one token has nothing to \
                    score"
                    .to_string(),
            });
        }
        self.check_prefill(tokens, "token_logprobs")?;
        let mut logprobs = Vec::with_capacity(tokens.len() - 1);
        for (i, &token) in tokens.iter().enumerate() {
            let model = self.model;
            model.forward(self, token)?;
            self.position += 1;
            if let Some(&next) = tokens.get(i + 1) {
                logprobs.push(log_softmax(&self.logits, next));
            }
        }
        Ok(logprobs)
    }

    /// Validate a prefill request (shared by
    /// [`prefill_tokens`](Self::prefill_tokens) and
    /// [`token_logprobs`](Self::token_logprobs)): non-empty,
    /// every id below vocab, and room in `max_seq_len`.
    fn check_prefill(&self, tokens: &[u32], caller: &str) -> Result<(), InferenceError> {
        if tokens.is_empty() {
            return Err(InferenceError::InvalidInput {
                reason: format!("{caller} requires a non-empty prompt: pass at least one token id"),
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
        Ok(())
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

    /// Live KV blocks in the session's paged cache, the pool
    /// capacity, and the live KV bytes (M6 Slice 1).
    /// `bytes = allocated * block_floats * 4`.
    #[must_use]
    pub fn cache_blocks(&self) -> (usize, usize, usize) {
        (
            self.cache.allocated_blocks(),
            self.cache.pool_capacity(),
            self.cache.allocated_blocks() * self.cache.block_floats() * size_of::<f32>(),
        )
    }

    /// Worst-case KV bytes for this session's pool capacity
    /// (M6 Slice 2): `pool_capacity * block_floats * 4`.
    /// This is the admission bound, not the live usage —
    /// see [`cache_blocks`](Self::cache_blocks) for that.
    #[must_use]
    pub fn cache_capacity_bytes(&self) -> usize {
        self.cache.pool_capacity() * self.cache.block_floats() * size_of::<f32>()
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
