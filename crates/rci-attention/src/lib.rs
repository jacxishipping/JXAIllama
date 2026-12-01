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

use rci_core::EngineError;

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
