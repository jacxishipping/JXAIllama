//! Quantized GEMV: `y = W x` for a weight stored in ggml layout.
//!
//! The weight has `ne = [cols, rows]` and is contiguous over the
//! input (`cols`) dimension, so output row `j` occupies the `j`-th
//! contiguous chunk of [`row_bytes`](crate::row_bytes) bytes. Each
//! output row is dequantized one at a time into the caller-provided
//! `scratch` buffer (at least `cols` long) and then dotted with `x`
//! using plain sequential F32 accumulation — the same order as
//! `rci_kernels::gemv`, so the F32 path matches it exactly and the
//! quantized paths match a whole-tensor dequantize-then-`gemv`
//! reference up to float rounding (in practice bitwise, since the
//! accumulation order is identical).
//!
//! The full weight is never expanded to F32: only one row lives in
//! `scratch` at a time. This is what keeps a 1.1B-parameter model
//! (a full F32 expansion would be ~4.4 GB) usable on this machine.
//!
//! M3 Slice 3 — dispatch: the public [`quantized_gemv`] dispatches
//! on the machine's usable feature set
//! ([`rci_kernels::FeatureSet`], detected once per process and
//! cached — detection reads the hardware report, so it must not
//! run per GEMV call). On x86-64 with `avx2` + `fma` usable, Q8_0
//! rows run through [`quantized_gemv_avx2`], which dequantizes
//! each 32-element block straight into AVX2 registers and
//! FMA-dots with `x`; no row-sized F32 expansion is created
//! beyond the existing scratch contract (`scratch` is still
//! validated, but the AVX2 path does not write it). Every other
//! dtype, and Q8_0 without usable AVX2/FMA, runs the scalar
//! path above. The AVX2 wrapper double-gates exactly like the
//! Slice 2 kernels: the `FeatureSet` dispatch plus an
//! `is_x86_feature_detected!` check immediately before the
//! `#[target_feature]` call, with the scalar fallback always
//! available. [`quantized_gemv_with_features`] is the testable
//! dispatch seam: it takes an explicit feature set, so tests
//! can force the scalar path on any machine.
//!
//! M3 Slice 4 — NEON: the same dispatch seam also selects the
//! NEON Q8_0 kernel ([`crate::neon::quantized_gemv_q8_0_neon`],
//! AArch64 only) when `neon` is usable. It dequantizes each
//! 32-element block straight into NEON registers and FMA-dots
//! with `x`, with no scratch buffer of its own (`scratch` is
//! still validated by the shared `validate`, but the NEON path
//! does not write it). Off AArch64 the NEON branch is never
//! selected, and Q8_0 without usable NEON runs the scalar path.
//!
//! Q4_0 stays scalar in this slice (documented, not half-landed):
//! unpacking packed 4-bit nibbles into AVX2 lanes needs a
//! shuffle/subtract sequence that does not fit cleanly here,
//! and Q4_0 is not the M2 hot path (the first model is Q8_0).
//! A Q4_0 AVX2 kernel is follow-up work, not a silent gap:
//! the scalar Q4_0 path is tested and remains the oracle.

use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
use half::f16;
use rci_kernels::FeatureSet;
use rci_tensor::DType;

#[cfg(target_arch = "x86_64")]
use crate::decode::Q8_0_BLOCK_BYTES;
use crate::decode::{BLOCK_ELEMENTS, dequantize, row_bytes};
use crate::error::QuantError;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256i, _mm_srli_si128, _mm256_add_ps, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps,
    _mm256_extracti128_si256, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_mul_ps,
    _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
};

/// The feature set usable on this machine, detected once per
/// process. Detection (`rci_hardware::discover`) reads
/// `/proc`/`/sys`, so it is far too expensive to run per GEMV
/// call — `quantized_gemv` is called ~7 times per layer per
/// token — and the usable set cannot change under a running
/// process, so caching it is safe.
fn detected_features() -> &'static FeatureSet {
    static FEATURES: OnceLock<FeatureSet> = OnceLock::new();
    FEATURES.get_or_init(FeatureSet::detect)
}

/// Whether the AVX2 Q8_0 kernel is the dispatched backend for
/// `features`: x86-64 only, and only when `avx2` and `fma` are
/// both usable. This is the single dispatch decision for this
/// module — the same `FeatureSet` mechanism the `rci-kernels`
/// registry uses.
fn avx2_q8_0_selected(features: &FeatureSet) -> bool {
    cfg!(target_arch = "x86_64") && features.has("avx2") && features.has("fma")
}

/// Whether the NEON Q8_0 kernel is the dispatched backend for
/// `features`: AArch64 only, and only when `neon` is usable.
/// This is the NEON half of the single dispatch decision for
/// this module — the same `FeatureSet` mechanism the
/// `rci-kernels` registry uses. AArch64-only (like the NEON
/// branch that calls it), so it is not dead code on targets
/// where the NEON kernel does not exist.
#[cfg(target_arch = "aarch64")]
fn neon_q8_0_selected(features: &FeatureSet) -> bool {
    cfg!(target_arch = "aarch64") && features.has("neon")
}

/// Validate the arguments of [`quantized_gemv`] exactly as the
/// M2 scalar path did (same errors, same order), and return the
/// encoded byte count of one row.
fn validate(
    dtype: DType,
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &[f32],
    scratch: &[f32],
) -> Result<usize, QuantError> {
    match dtype {
        DType::Q8_0 | DType::Q4_0 | DType::F32 => {}
        other => {
            return Err(QuantError::UnsupportedDtype {
                dtype: other,
                operation: "quantized_gemv",
            });
        }
    }
    if dtype.is_quantized() && !cols.is_multiple_of(BLOCK_ELEMENTS) {
        return Err(QuantError::ColsNotMultipleOfBlock { dtype, cols });
    }
    // `row_bytes` returns `None` only on overflow (quantized cols
    // are already known to be a whole number of blocks); report the
    // saturated value rather than panicking.
    let Some(row) = row_bytes(dtype, cols) else {
        return Err(QuantError::LengthMismatch {
            dtype,
            what: "weight data",
            expected: usize::MAX,
            got: weight.len(),
        });
    };
    let expected_weight = rows.saturating_mul(row);
    if weight.len() != expected_weight {
        return Err(QuantError::LengthMismatch {
            dtype,
            what: "weight data",
            expected: expected_weight,
            got: weight.len(),
        });
    }
    if x.len() != cols {
        return Err(QuantError::LengthMismatch {
            dtype,
            what: "input vector",
            expected: cols,
            got: x.len(),
        });
    }
    if y.len() != rows {
        return Err(QuantError::LengthMismatch {
            dtype,
            what: "output vector",
            expected: rows,
            got: y.len(),
        });
    }
    if scratch.len() < cols {
        return Err(QuantError::LengthMismatch {
            dtype,
            what: "scratch",
            expected: cols,
            got: scratch.len(),
        });
    }
    Ok(row)
}

/// The scalar rows loop (the M2 path, unchanged): dequantize
/// one row at a time into `scratch`, then dot it with `x` in
/// sequential order. This is the correctness oracle for the
/// AVX2 kernel, and the fallback whenever AVX2 is not usable.
/// `row` is the validated encoded byte count of one row.
///
/// The argument list mirrors the public `quantized_gemv`
/// signature (plus the validated row size), so grouping it
/// into a struct would only hide the call-site correspondence.
#[allow(clippy::too_many_arguments)]
fn gemv_scalar_rows(
    dtype: DType,
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
    scratch: &mut [f32],
    row: usize,
) -> Result<(), QuantError> {
    for j in 0..rows {
        // `j < rows` and `rows * row` did not overflow, so `j * row`
        // and `j * row + row` cannot overflow either, and the slice
        // is in bounds because `weight.len() == rows * row`.
        let row_data = &weight[j * row..(j + 1) * row];
        dequantize(dtype, row_data, &mut scratch[..cols])?;
        let mut acc = 0.0_f32;
        for (w, &xv) in scratch[..cols].iter().zip(x.iter()) {
            acc += *w * xv;
        }
        y[j] = acc;
    }
    Ok(())
}

/// Compute `y = W x` where `W` is a `rows x cols` weight stored in
/// ggml layout with the given dtype.
///
/// Supported dtypes are Q8_0, Q4_0 and F32. For the quantized
/// dtypes `cols` must be a multiple of 32 (the block size).
/// `weight` must hold exactly `rows * row_bytes(dtype, cols)` bytes,
/// `x` exactly `cols` elements, `y` exactly `rows` elements, and
/// `scratch` at least `cols` elements. Lengths are validated with
/// checked arithmetic; any mismatch is a [`QuantError`], never a
/// panic.
///
/// Dispatch: Q8_0 runs the AVX2 kernel on x86-64 when `avx2`
/// and `fma` are usable on this machine, or the NEON kernel on
/// AArch64 when `neon` is usable (see the module docs); Q4_0
/// and F32 always run the scalar path, as does Q8_0 on a
/// machine without usable AVX2/FMA or NEON. AVX2/NEON reorder
/// accumulation, so Q8_0 results may differ from the scalar
/// oracle within the M3 tolerance (max abs diff ≤ 1e-4 relative
/// to the result's magnitude); they are deterministic for a
/// given machine.
pub fn quantized_gemv(
    dtype: DType,
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
    scratch: &mut [f32],
) -> Result<(), QuantError> {
    quantized_gemv_with_features(
        dtype,
        weight,
        rows,
        cols,
        x,
        y,
        scratch,
        detected_features(),
    )
}

/// [`quantized_gemv`] with an explicit feature set: the testable
/// dispatch seam. Passing [`FeatureSet::empty`] forces the scalar
/// path (the oracle); passing a set containing `avx2` and `fma`
/// selects the AVX2 Q8_0 kernel on x86-64, and a set containing
/// `neon` selects the NEON Q8_0 kernel on AArch64. Same signature
/// and error behavior as [`quantized_gemv`].
///
/// The argument list mirrors the public `quantized_gemv`
/// signature (plus the explicit feature set) — see
/// `gemv_scalar_rows` for why it is not grouped.
#[allow(clippy::too_many_arguments)]
pub fn quantized_gemv_with_features(
    dtype: DType,
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
    scratch: &mut [f32],
    features: &FeatureSet,
) -> Result<(), QuantError> {
    let row = validate(dtype, weight, rows, cols, x, y, scratch)?;
    // NEON branch is AArch64-only: `crate::neon` does not exist
    // on other targets, so the branch itself is cfg-gated (not
    // just the `neon_q8_0_selected` check, which is a runtime
    // `cfg!` and would still leave an unresolvable path).
    #[cfg(target_arch = "aarch64")]
    if dtype == DType::Q8_0 && neon_q8_0_selected(features) {
        return crate::neon::quantized_gemv_q8_0_neon(weight, rows, cols, x, y);
    }
    if dtype == DType::Q8_0 && avx2_q8_0_selected(features) {
        return gemv_q8_0_dispatch(weight, rows, cols, x, y, scratch, row);
    }
    gemv_scalar_rows(dtype, weight, rows, cols, x, y, scratch, row)
}

/// Q8_0 via the AVX2 kernel when it is usable, else the scalar
/// rows. On x86-64 this delegates to [`quantized_gemv_avx2`],
/// which re-checks the features with `is_x86_feature_detected!`
/// and falls back to scalar itself; on other targets the scalar
/// rows run directly (the AVX2 branch is never selected there).
#[cfg(target_arch = "x86_64")]
fn gemv_q8_0_dispatch(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
    scratch: &mut [f32],
    row: usize,
) -> Result<(), QuantError> {
    let _ = row;
    quantized_gemv_avx2(DType::Q8_0, weight, rows, cols, x, y, scratch)
}

#[cfg(not(target_arch = "x86_64"))]
fn gemv_q8_0_dispatch(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
    scratch: &mut [f32],
    row: usize,
) -> Result<(), QuantError> {
    gemv_scalar_rows(DType::Q8_0, weight, rows, cols, x, y, scratch, row)
}

/// Whether AVX2 and FMA are usable on this CPU right now
/// (x86-64 only). The second gate, mirroring the Slice 2
/// kernels: the `FeatureSet` dispatch above is the first gate,
/// this check runs immediately before the `#[target_feature]`
/// call so an AVX2 instruction can never execute on a machine
/// that does not support it.
#[cfg(target_arch = "x86_64")]
fn avx2_fma_usable() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// AVX2 Q8_0 quantized GEMV (x86-64 only). Same contract as
/// [`quantized_gemv`]: same validation and errors, same
/// `scratch` requirement.
///
/// For Q8_0 with AVX2+FMA usable, each 32-element block is
/// dequantized straight into AVX2 registers — the F16 scale
/// to a broadcast F32, the 32 int8 values widened to four
/// 8-wide F32 lanes — and FMA-dotted with `x`, with no
/// row-sized F32 expansion (`scratch` is validated but not
/// written by the AVX2 path). For any other dtype, or when
/// AVX2/FMA are not usable, this runs the scalar path, so it
/// is safe to call unconditionally on x86-64. Results differ
/// from the scalar oracle only by accumulation reordering
/// (M3 tolerance: ≤ 1e-4 relative).
#[cfg(target_arch = "x86_64")]
pub fn quantized_gemv_avx2(
    dtype: DType,
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
    scratch: &mut [f32],
) -> Result<(), QuantError> {
    let row = validate(dtype, weight, rows, cols, x, y, scratch)?;
    if dtype == DType::Q8_0 && avx2_fma_usable() {
        // SAFETY (call of a `#[target_feature]` function):
        // 1. Pointer validity: `weight`, `x` and `y` are
        //    borrowed slices, valid for their lengths.
        // 2. Bounds: the inner function only touches
        //    `0..rows * (cols / 32 * 34)` in `weight`,
        //    `0..cols` in `x`, `0..rows` in `y` (lengths
        //    checked by `validate` above; `cols` is a
        //    multiple of 32 for Q8_0, so there is no tail).
        // 3. Alignment: all loads inside are unaligned
        //    (`loadu`); `&[u8]` / `&[f32]` give 1-/4-byte
        //    alignment, which is all `loadu` needs.
        // 4. Aliasing: `weight` and `x` are shared borrows
        //    and only read; `y` is a unique borrow, written
        //    once per row after its dot product is complete.
        // 5. Feature preconditions: `avx2` and `fma` were
        //    just confirmed with `is_x86_feature_detected!`
        //    above (and by the `FeatureSet` dispatch before
        //    this wrapper is reached from `quantized_gemv`).
        // 6. Thread-safety: pure function over caller-owned
        //    slices; no shared mutable state.
        unsafe { quantized_gemv_q8_0_avx2_inner(weight, rows, cols, x, y) }
        Ok(())
    } else {
        gemv_scalar_rows(dtype, weight, rows, cols, x, y, scratch, row)
    }
}

/// # Safety
///
/// The caller must have confirmed that `avx2` and `fma` are
/// usable on this CPU (see [`quantized_gemv_avx2`]); `weight`
/// must hold exactly `rows * (cols / 32 * 34)` bytes, `x`
/// exactly `cols` elements with `cols` a multiple of 32, and
/// `y` exactly `rows` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantized_gemv_q8_0_avx2_inner(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) {
    let blocks = cols / 32;
    let row_bytes = blocks * Q8_0_BLOCK_BYTES;
    // SAFETY (AVX2 per-row Q8_0 dequantize-and-dot):
    // 1. Pointer validity: `weight`, `x` and `y` are
    //    borrowed slices, valid for their lengths and alive
    //    for the whole call; `row_ptr` / `block` are derived
    //    from `weight.as_ptr()` by in-bounds offsets (point
    //    2), `x_ptr` from `x.as_ptr()`.
    // 2. Bounds: `j < rows` and `rows * row_bytes` equals
    //    `weight.len()` (validated by the caller), so
    //    `j * row_bytes + b * 34 + 34 <= weight.len()` for
    //    every block: the 2 scale bytes and the 32 int8
    //    bytes of each block stay inside its row. Each
    //    8-lane `x` load stays inside its block
    //    (`b * 32 + 24 + 7 < (b + 1) * 32 <= cols`); `buf`
    //    is a stack array of exactly 8 `f32`; `y[j]` is
    //    written once per row with `j < rows`.
    // 3. Alignment: only unaligned loads/stores
    //    (`loadu`/`storeu`) are used; no 32-byte alignment
    //    is assumed for the mmap-backed weight bytes or `x`.
    // 4. Aliasing: `weight` and `x` are only read; `y` is
    //    a unique borrow, and each `y[j]` is written only
    //    after its row's dot product (which reads
    //    `weight`/`x` only) is complete. The four
    //    accumulators are fresh stack locals.
    // 5. Feature preconditions: this function is only
    //    called from [`quantized_gemv_avx2`] after `avx2`
    //    and `fma` were confirmed with
    //    `is_x86_feature_detected!`.
    // 6. Thread-safety: operates only on its arguments and
    //    stack locals; no shared mutable state.
    unsafe {
        for j in 0..rows {
            let row_ptr = weight.as_ptr().add(j * row_bytes);
            // One accumulator per 8-lane group, so the four
            // FMA chains of a block run independently; they
            // are combined once per row below.
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            for b in 0..blocks {
                let block = row_ptr.add(b * Q8_0_BLOCK_BYTES);
                let scale = f16::from_bits(u16::from_le_bytes([*block, *block.add(1)])).to_f32();
                let scale_v = _mm256_set1_ps(scale);
                // 32 int8 values as one unaligned 256-bit load.
                let q = _mm256_loadu_si256(block.add(2) as *const __m256i);
                let lo = _mm256_extracti128_si256::<0>(q);
                let hi = _mm256_extracti128_si256::<1>(q);
                let x_ptr = x.as_ptr().add(b * 32);
                // Elements 0..8: low 8 bytes of the low half.
                acc0 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), scale_v),
                    _mm256_loadu_ps(x_ptr),
                    acc0,
                );
                // Elements 8..16: high 8 bytes of the low half.
                acc1 = _mm256_fmadd_ps(
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo))),
                        scale_v,
                    ),
                    _mm256_loadu_ps(x_ptr.add(8)),
                    acc1,
                );
                // Elements 16..24: low 8 bytes of the high half.
                acc2 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), scale_v),
                    _mm256_loadu_ps(x_ptr.add(16)),
                    acc2,
                );
                // Elements 24..32: high 8 bytes of the high half.
                acc3 = _mm256_fmadd_ps(
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi))),
                        scale_v,
                    ),
                    _mm256_loadu_ps(x_ptr.add(24)),
                    acc3,
                );
            }
            let total = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
            let mut buf = [0.0_f32; 8];
            _mm256_storeu_ps(buf.as_mut_ptr(), total);
            let mut s = 0.0_f32;
            for v in buf {
                s += v;
            }
            *y.as_mut_ptr().add(j) = s;
        }
    }
}
