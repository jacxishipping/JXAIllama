//! rci-attention: RoPE, causal GQA attention, and KV cache.
//!
//! Scalar F32 reference implementations (M2 Slice 3). No kernel in
//! this crate claims SIMD: everything here is the scalar reference
//! that optimized kernels (M3) must match.
//!
//! # RoPE pairing convention
//!
//! This crate uses the llama.cpp pairing: a head vector of length
//! `d` is split into `d / 2` adjacent pairs `(x[2i], x[2i+1])` and
//! pair `i` is rotated by `pos * theta^(-2i/d)`. The Hugging Face
//! `rotate_half` pairing (first half against second half) is a
//! different convention and is **not** used here.
//!
//! # KV cache layout
//!
//! Per layer, K and V are flat F32 vectors of length
//! `max_seq * kv_heads * head_dim`. Within one position, a head's
//! elements are contiguous: head `h` at position `p` starts at
//! offset `(p * kv_heads + h) * head_dim`.

use std::sync::OnceLock;

use rci_core::EngineError;
#[cfg(target_arch = "x86_64")]
use rci_kernels::dot_avx2;
#[cfg(target_arch = "aarch64")]
use rci_kernels::dot_neon;
use rci_kernels::{FeatureSet, KernelBackend, KernelOp, Registry, dot};

pub mod paged;

pub use paged::PagedKvCache;

/// Per-layer key/value storage for causal attention.
///
/// One [`KvCache`] holds every layer's K and V rows for a single
/// sequence. Appends must be in increasing position order per
/// layer with no gaps: appending at `pos` requires
/// `pos == positions(layer)` (the next unfilled position).
/// Out-of-order appends, gaps, and appends past `max_seq` are
/// errors, never silent truncation or reordering.
///
/// `positions(layer)` tracks a per-layer filled length, so layers
/// may be filled independently (e.g. a forward pass that appends
/// to every layer in turn still satisfies the per-layer order).
#[derive(Debug, Clone)]
pub struct KvCache {
    layers: usize,
    max_seq: usize,
    kv_heads: usize,
    head_dim: usize,
    /// `k[layer]` is flat `[max_seq][kv_heads][head_dim]`, F32.
    k: Vec<Vec<f32>>,
    /// `v[layer]` is flat `[max_seq][kv_heads][head_dim]`, F32.
    v: Vec<Vec<f32>>,
    /// `filled[layer]` is the highest appended position + 1.
    filled: Vec<usize>,
}

impl KvCache {
    /// Create an empty cache.
    ///
    /// Errors with [`EngineError::InvalidShape`] when any dimension
    /// is zero, or when the per-layer capacity
    /// `max_seq * kv_heads * head_dim` overflows `usize`.
    pub fn new(
        layers: usize,
        max_seq: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, EngineError> {
        if layers == 0 || max_seq == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(EngineError::InvalidShape {
                what: "KvCache".to_string(),
                shape: vec![layers, max_seq, kv_heads, head_dim],
                reason: "layers, max_seq, kv_heads and head_dim must all be non-zero".to_string(),
            });
        }
        let per_layer = max_seq
            .checked_mul(kv_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| EngineError::InvalidShape {
                what: "KvCache".to_string(),
                shape: vec![layers, max_seq, kv_heads, head_dim],
                reason: "per-layer capacity max_seq * kv_heads * head_dim overflows usize"
                    .to_string(),
            })?;
        // Total allocation is bounded by `layers * per_layer`; check
        // it too so a huge layer count fails before allocating.
        let _total = layers
            .checked_mul(per_layer)
            .ok_or_else(|| EngineError::InvalidShape {
                what: "KvCache".to_string(),
                shape: vec![layers, max_seq, kv_heads, head_dim],
                reason: "total capacity layers * max_seq * kv_heads * head_dim overflows usize"
                    .to_string(),
            })?;
        Ok(Self {
            layers,
            max_seq,
            kv_heads,
            head_dim,
            k: vec![vec![0.0; per_layer]; layers],
            v: vec![vec![0.0; per_layer]; layers],
            filled: vec![0; layers],
        })
    }

    /// Append one position's K and V for one layer.
    ///
    /// `k` and `v` must each have length `kv_heads * head_dim`
    /// (all KV heads, head-major: head `h` occupies
    /// `k[h * head_dim .. (h + 1) * head_dim]`). `pos` must be the
    /// next unfilled position for this layer
    /// (`pos == positions(layer)`); anything else — a gap, an
    /// out-of-order position, or `pos >= max_seq` — is an error.
    pub fn append(
        &mut self,
        layer: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), EngineError> {
        if layer >= self.layers {
            return Err(EngineError::InvalidShape {
                what: "KvCache::append".to_string(),
                shape: vec![layer, pos],
                reason: format!(
                    "layer {layer} out of range: cache has {} layers",
                    self.layers
                ),
            });
        }
        if pos >= self.max_seq {
            return Err(EngineError::InvalidShape {
                what: "KvCache::append".to_string(),
                shape: vec![layer, pos],
                reason: format!("position {pos} out of range: max_seq is {}", self.max_seq),
            });
        }
        let expected = self.kv_heads * self.head_dim;
        if k.len() != expected || v.len() != expected {
            return Err(EngineError::InvalidShape {
                what: "KvCache::append".to_string(),
                shape: vec![k.len(), v.len()],
                reason: format!("k and v must each have length kv_heads * head_dim = {expected}"),
            });
        }
        if pos != self.filled[layer] {
            return Err(EngineError::InvalidShape {
                what: "KvCache::append".to_string(),
                shape: vec![layer, pos],
                reason: format!(
                    "positions must be appended in order with no gaps: next position for layer {layer} is {}, got {pos}",
                    self.filled[layer]
                ),
            });
        }
        let offset = pos * self.kv_heads * self.head_dim;
        self.k[layer][offset..offset + expected].copy_from_slice(k);
        self.v[layer][offset..offset + expected].copy_from_slice(v);
        self.filled[layer] += 1;
        Ok(())
    }

    /// The K row for one KV head at one position, or `None` when
    /// the layer, position, or head is out of range, or the
    /// position has not been appended yet.
    pub fn k_row(&self, layer: usize, pos: usize, kv_head: usize) -> Option<&[f32]> {
        self.row(&self.k, layer, pos, kv_head)
    }

    /// The V row for one KV head at one position, or `None` when
    /// the layer, position, or head is out of range, or the
    /// position has not been appended yet.
    pub fn v_row(&self, layer: usize, pos: usize, kv_head: usize) -> Option<&[f32]> {
        self.row(&self.v, layer, pos, kv_head)
    }

    /// The whole K store for one layer, for strided per-head
    /// access (M5 Slice 4): head `h`'s row at position `p`
    /// starts at `(p * kv_heads + h) * head_dim`, so rows for
    /// one head are strided by `kv_heads * head_dim`. Returns
    /// `None` for an out-of-range layer. The caller must only
    /// read positions below `positions(layer)`.
    pub fn k_layer(&self, layer: usize) -> Option<&[f32]> {
        self.k.get(layer).map(Vec::as_slice)
    }

    /// The whole V store for one layer, same layout as
    /// [`KvCache::k_layer`].
    pub fn v_layer(&self, layer: usize) -> Option<&[f32]> {
        self.v.get(layer).map(Vec::as_slice)
    }

    fn row<'a>(
        &'a self,
        store: &'a [Vec<f32>],
        layer: usize,
        pos: usize,
        kv_head: usize,
    ) -> Option<&'a [f32]> {
        if layer >= self.layers || kv_head >= self.kv_heads || pos >= self.filled[layer] {
            return None;
        }
        let offset = (pos * self.kv_heads + kv_head) * self.head_dim;
        Some(&store[layer][offset..offset + self.head_dim])
    }

    /// Clear every entry to zero and reset all filled lengths.
    pub fn reset(&mut self) {
        for layer in self.k.iter_mut().chain(self.v.iter_mut()) {
            layer.fill(0.0);
        }
        self.filled.fill(0);
    }

    /// Number of layers in the cache.
    pub fn layers(&self) -> usize {
        self.layers
    }

    /// Maximum sequence length (capacity per layer).
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Number of KV heads per position.
    pub fn kv_heads(&self) -> usize {
        self.kv_heads
    }

    /// Head dimension.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Highest appended position + 1 for `layer` (0 when empty).
    /// Returns 0 for an out-of-range layer.
    pub fn positions(&self, layer: usize) -> usize {
        self.filled.get(layer).copied().unwrap_or(0)
    }
}

/// Apply rotary position embedding (llama.cpp pairing) to a single
/// query head vector `q` and a single key head vector `k`, in place.
///
/// Pair `(x[2i], x[2i+1])` is rotated by
/// `pos * theta^(-2i / head_dim)`. Both slices must have length
/// `head_dim`, which must be non-zero and even; `theta` must be
/// finite and positive. Violations return
/// [`EngineError::InvalidShape`].
pub fn apply_rope(
    q: &mut [f32],
    k: &mut [f32],
    pos: usize,
    theta: f32,
    head_dim: usize,
) -> Result<(), EngineError> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(EngineError::InvalidShape {
            what: "apply_rope".to_string(),
            shape: vec![head_dim],
            reason: "head_dim must be non-zero and even (vectors are rotated in adjacent pairs)"
                .to_string(),
        });
    }
    if q.len() != head_dim || k.len() != head_dim {
        return Err(EngineError::InvalidShape {
            what: "apply_rope".to_string(),
            shape: vec![q.len(), k.len()],
            reason: format!("q and k must each have length head_dim = {head_dim}"),
        });
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(EngineError::InvalidShape {
            what: "apply_rope".to_string(),
            shape: vec![head_dim],
            reason: "theta must be finite and positive".to_string(),
        });
    }
    let pos = pos as f32;
    for i in 0..head_dim / 2 {
        let freq = theta.powf(-2.0 * i as f32 / head_dim as f32);
        let angle = pos * freq;
        let (cos, sin) = (angle.cos(), angle.sin());
        rotate_pair(q, 2 * i, cos, sin);
        rotate_pair(k, 2 * i, cos, sin);
    }
    Ok(())
}

fn rotate_pair(x: &mut [f32], i: usize, cos: f32, sin: f32) {
    let (x0, x1) = (x[i], x[i + 1]);
    x[i] = x0 * cos - x1 * sin;
    x[i + 1] = x0 * sin + x1 * cos;
}

/// Causal single-head attention for one query vector (scalar F32
/// reference).
///
/// `keys` and `values` are flat row-major `[positions][head_dim]`.
/// `scores[p] = dot(q, keys[p]) / sqrt(head_dim)`, followed by a
/// two-pass softmax in F32 (max subtraction), then
/// `out = sum_p softmax_p * values[p]`.
///
/// Causality is the caller's job: pass only positions `0..=pos`
/// (i.e. `positions = pos + 1`). There is no masking parameter.
///
/// Errors with [`EngineError::InvalidShape`] when `head_dim` is
/// zero, `positions` is zero, `q`/`out` do not have length
/// `head_dim`, or `keys`/`values` do not have length
/// `positions * head_dim` (checked arithmetic).
pub fn attend(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    positions: usize,
    head_dim: usize,
    out: &mut [f32],
) -> Result<(), EngineError> {
    if head_dim == 0 {
        return Err(EngineError::InvalidShape {
            what: "attend".to_string(),
            shape: vec![head_dim],
            reason: "head_dim must be non-zero".to_string(),
        });
    }
    if positions == 0 {
        return Err(EngineError::InvalidShape {
            what: "attend".to_string(),
            shape: vec![positions, head_dim],
            reason: "positions must be non-zero: softmax over an empty set is undefined"
                .to_string(),
        });
    }
    let expected_kv = positions
        .checked_mul(head_dim)
        .ok_or_else(|| EngineError::InvalidShape {
            what: "attend".to_string(),
            shape: vec![positions, head_dim],
            reason: "positions * head_dim overflows usize".to_string(),
        })?;
    if q.len() != head_dim || out.len() != head_dim {
        return Err(EngineError::InvalidShape {
            what: "attend".to_string(),
            shape: vec![q.len(), out.len()],
            reason: format!("q and out must each have length head_dim = {head_dim}"),
        });
    }
    if keys.len() != expected_kv || values.len() != expected_kv {
        return Err(EngineError::InvalidShape {
            what: "attend".to_string(),
            shape: vec![keys.len(), values.len()],
            reason: format!(
                "keys and values must each have length positions * head_dim = {expected_kv}"
            ),
        });
    }

    let scale = 1.0 / (head_dim as f32).sqrt();
    // Pass 1: scores and their max.
    let mut scores = vec![0.0_f32; positions];
    let mut max_score = f32::NEG_INFINITY;
    for p in 0..positions {
        let row = &keys[p * head_dim..(p + 1) * head_dim];
        let mut s = 0.0_f32;
        for j in 0..head_dim {
            s += q[j] * row[j];
        }
        s *= scale;
        scores[p] = s;
        if s > max_score {
            max_score = s;
        }
    }
    // Pass 2: softmax weights (max subtraction for stability).
    let mut weight_sum = 0.0_f32;
    for score in scores.iter_mut() {
        *score = (*score - max_score).exp();
        weight_sum += *score;
    }
    // Weighted sum of V.
    out.fill(0.0);
    for p in 0..positions {
        let w = scores[p] / weight_sum;
        let row = &values[p * head_dim..(p + 1) * head_dim];
        for j in 0..head_dim {
            out[j] += w * row[j];
        }
    }
    Ok(())
}

/// The dot-product backend selected for this process (M5
/// Slice 4): resolved once, so [`attend_blocked`] does not
/// pay a registry scan per score.
fn dot_backend() -> KernelBackend {
    static BACKEND: OnceLock<KernelBackend> = OnceLock::new();
    *BACKEND.get_or_init(|| {
        Registry::default_registry()
            .select_or_scalar(KernelOp::Dot, &FeatureSet::detect())
            .backend
    })
}

/// One dot product through the selected backend (M5 Slice 4).
fn dot_dispatched(q: &[f32], row: &[f32]) -> Result<f32, EngineError> {
    let result = match dot_backend() {
        #[cfg(target_arch = "x86_64")]
        KernelBackend::Avx2 => dot_avx2(q, row),
        #[cfg(target_arch = "aarch64")]
        KernelBackend::Neon => dot_neon(q, row),
        _ => dot(q, row),
    };
    result.map_err(|e| EngineError::ExecutionFailed {
        op: "attend_blocked".to_string(),
        reason: format!("dot product failed: {e}"),
    })
}

/// Resumable online-softmax state (M6 Slice 1).
///
/// One [`OnlineSoftmax`] holds the running max `m`, the running
/// sum `l`, and the output accumulator for a single query head,
/// across any number of [`attend_blocked_into`] calls. This is
/// what makes attention over a *paged* KV cache possible: each
/// block of positions is processed in turn, resuming the state,
/// and [`OnlineSoftmax::finish`] divides by the final sum —
/// exactly the result [`attend_blocked`] computes in one call
/// over the same positions, within the test tolerance.
///
/// The state also owns the per-block score scratch (grown to
/// the largest `block` seen, never shrunk), so repeated calls
/// do not re-allocate it.
#[derive(Debug, Clone)]
pub struct OnlineSoftmax {
    /// Running max score so far (`-inf` before any position).
    m: f32,
    /// Running sum of `exp(score - m)` so far.
    l: f32,
    /// Output accumulator (not yet divided by `l`).
    acc: Vec<f32>,
    /// Score scratch, at least as long as the largest `block`
    /// processed so far.
    scores: Vec<f32>,
}

impl OnlineSoftmax {
    /// A fresh state for one query head of length `head_dim`.
    /// `head_dim` may be zero here — the first
    /// [`attend_blocked_into`] call validates it and fails
    /// before touching the state.
    #[must_use]
    pub fn new(head_dim: usize) -> Self {
        Self {
            m: f32::NEG_INFINITY,
            l: 0.0,
            acc: vec![0.0; head_dim],
            scores: Vec::new(),
        }
    }

    /// Head dimension this state was created for.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.acc.len()
    }

    /// Whether any positions have been processed yet
    /// (`l` is zero exactly when nothing has been).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.l == 0.0
    }

    /// Finalize: `out[j] = acc[j] / l`.
    ///
    /// Errors with [`EngineError::InvalidShape`] when `out`
    /// does not have length `head_dim`, or when no positions
    /// have been processed (dividing by a zero sum is
    /// undefined — the same empty-softmax rule as
    /// [`attend`]).
    pub fn finish(&self, out: &mut [f32]) -> Result<(), EngineError> {
        if out.len() != self.acc.len() {
            return Err(EngineError::InvalidShape {
                what: "OnlineSoftmax::finish".to_string(),
                shape: vec![out.len(), self.acc.len()],
                reason: format!("out must have length head_dim = {}", self.acc.len()),
            });
        }
        if self.l == 0.0 {
            return Err(EngineError::InvalidShape {
                what: "OnlineSoftmax::finish".to_string(),
                shape: vec![self.acc.len()],
                reason: "no positions processed: softmax over an empty set is undefined"
                    .to_string(),
            });
        }
        for j in 0..self.acc.len() {
            out[j] = self.acc[j] / self.l;
        }
        Ok(())
    }
}

/// Causal single-head attention for one query vector, in
/// blocks, resuming an [`OnlineSoftmax`] state (M6 Slice 1).
///
/// The same computation as [`attend_blocked`], but the state
/// carries across calls: call it once per block of positions
/// (for a paged cache, once per KV block), then
/// [`OnlineSoftmax::finish`]. A single call over all
/// positions followed by `finish` is exactly what
/// [`attend_blocked`] does.
///
/// Validation and error messages match [`attend_blocked`],
/// plus a check that `state` was created for this
/// `head_dim`.
#[allow(clippy::too_many_arguments)]
pub fn attend_blocked_into(
    q: &[f32],
    keys: &[f32],
    key_start: usize,
    values: &[f32],
    value_start: usize,
    stride: usize,
    positions: usize,
    head_dim: usize,
    block: usize,
    state: &mut OnlineSoftmax,
) -> Result<(), EngineError> {
    if head_dim == 0 {
        return Err(EngineError::InvalidShape {
            what: "attend_blocked".to_string(),
            shape: vec![head_dim],
            reason: "head_dim must be non-zero".to_string(),
        });
    }
    if positions == 0 {
        return Err(EngineError::InvalidShape {
            what: "attend_blocked".to_string(),
            shape: vec![positions, head_dim],
            reason: "positions must be non-zero: softmax over an empty set is undefined"
                .to_string(),
        });
    }
    if block == 0 {
        return Err(EngineError::InvalidShape {
            what: "attend_blocked".to_string(),
            shape: vec![block],
            reason: "block must be non-zero".to_string(),
        });
    }
    if stride < head_dim {
        return Err(EngineError::InvalidShape {
            what: "attend_blocked".to_string(),
            shape: vec![stride, head_dim],
            reason: "stride must be at least head_dim, or rows would overlap".to_string(),
        });
    }
    if q.len() != head_dim {
        return Err(EngineError::InvalidShape {
            what: "attend_blocked".to_string(),
            shape: vec![q.len()],
            reason: format!("q must have length head_dim = {head_dim}"),
        });
    }
    if state.acc.len() != head_dim {
        return Err(EngineError::InvalidShape {
            what: "attend_blocked".to_string(),
            shape: vec![state.acc.len(), head_dim],
            reason: format!(
                "state was created for head_dim = {}, not {head_dim}",
                state.acc.len()
            ),
        });
    }
    // The last row read is `start + (positions - 1) * stride
    // + head_dim`; it must fit inside the store.
    for (what, store, start) in [("keys", keys, key_start), ("values", values, value_start)] {
        let last = start
            .checked_add((positions - 1).checked_mul(stride).ok_or_else(|| {
                EngineError::InvalidShape {
                    what: "attend_blocked".to_string(),
                    shape: vec![positions, stride],
                    reason: "(positions - 1) * stride overflows usize".to_string(),
                }
            })?)
            .and_then(|n| n.checked_add(head_dim));
        match last {
            Some(end) if end <= store.len() => {}
            _ => {
                return Err(EngineError::InvalidShape {
                    what: "attend_blocked".to_string(),
                    shape: vec![store.len(), start],
                    reason: format!(
                        "{what} is too short for {positions} strided rows starting at {start}"
                    ),
                });
            }
        }
    }

    let scale = 1.0 / (head_dim as f32).sqrt();
    // The score scratch grows to the largest block seen and
    // is reused across calls.
    if state.scores.len() < block {
        state.scores.resize(block, 0.0);
    }
    let mut p = 0;
    while p < positions {
        let b = (positions - p).min(block);
        // Scores for this block, and the block max.
        let mut m_b = f32::NEG_INFINITY;
        for (i, score) in state.scores.iter_mut().take(b).enumerate() {
            let row_start = key_start + (p + i) * stride;
            let row = &keys[row_start..row_start + head_dim];
            let s = dot_dispatched(q, row)? * scale;
            *score = s;
            if s > m_b {
                m_b = s;
            }
        }
        // Rescale the running state to the new max. On the
        // first block `state.m` is -inf, so `alpha` is 0 and
        // the empty accumulator stays empty.
        let m_new = state.m.max(m_b);
        let alpha = (state.m - m_new).exp();
        for a in state.acc.iter_mut() {
            *a *= alpha;
        }
        state.l *= alpha;
        // Accumulate this block's contributions.
        for (i, &score) in state.scores.iter().take(b).enumerate() {
            let w = (score - m_new).exp();
            state.l += w;
            let row_start = value_start + (p + i) * stride;
            let vrow = &values[row_start..row_start + head_dim];
            for j in 0..head_dim {
                state.acc[j] += w * vrow[j];
            }
        }
        state.m = m_new;
        p += b;
    }
    Ok(())
}

/// Causal single-head attention for one query vector, in
/// blocks (M5 Slice 4, tiled online softmax).
///
/// Same result as [`attend`] within the test tolerance, but
/// it never materializes the score vector: it processes K/V
/// in blocks of `block` positions with a running max `m`, a
/// running sum `l`, and an output accumulator, rescaling the
/// accumulator when a later block raises the max. Only one
/// block of scores (at most `block` F32) is held at a time.
///
/// K/V are strided, not contiguous: head `h`'s row at
/// position `p` starts at `key_start + p * stride` in
/// `keys` (same for `values` with `value_start`). This is
/// the [`KvCache`] layout — `key_start = h * head_dim`,
/// `stride = kv_heads * head_dim` — so the batched model
/// path reads K/V straight from the cache with no gather
/// copies. For contiguous K/V, pass `key_start = 0`,
/// `value_start = 0`, `stride = head_dim`.
///
/// The per-row scores use the registry-dispatched dot
/// product (AVX2/NEON where available); the V accumulation
/// is a plain loop the compiler vectorizes.
///
/// Errors with [`EngineError::InvalidShape`] when
/// `head_dim` or `block` is zero, `positions` is zero,
/// `q`/`out` do not have length `head_dim`, `stride` is
/// smaller than `head_dim` (rows would overlap), or the
/// strided rows would run past the end of `keys`/`values`
/// (checked arithmetic).
#[allow(clippy::too_many_arguments)]
pub fn attend_blocked(
    q: &[f32],
    keys: &[f32],
    key_start: usize,
    values: &[f32],
    value_start: usize,
    stride: usize,
    positions: usize,
    head_dim: usize,
    block: usize,
    out: &mut [f32],
) -> Result<(), EngineError> {
    if out.len() != head_dim {
        return Err(EngineError::InvalidShape {
            what: "attend_blocked".to_string(),
            shape: vec![out.len(), head_dim],
            reason: format!("out must have length head_dim = {head_dim}"),
        });
    }
    let mut state = OnlineSoftmax::new(head_dim);
    attend_blocked_into(
        q,
        keys,
        key_start,
        values,
        value_start,
        stride,
        positions,
        head_dim,
        block,
        &mut state,
    )?;
    state.finish(out)
}
