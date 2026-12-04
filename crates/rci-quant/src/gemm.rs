//! Quantized matrix-matrix multiplication: scalar reference + AVX2/NEON.
//!
//! [`quantized_gemm`] computes `C = alpha * (W_q x X) + beta * C`,
//! where `W_q` is a `rows x cols` weight matrix in a quantized
//! layout (Q8_0 or Q4_0, row-major rows of `cols` elements),
//! `X` is an F32 `cols x n` matrix (row-major), and `C` is an
//! F32 `rows x n` matrix (row-major).
//!
//! The scalar path is the correctness oracle: for each output
//! element it dequantizes one weight row into caller scratch
//! and dots it with the `X` column, accumulating sequentially
//! in F32 — the literal decode-then-GEMM. SIMD paths (AVX2
//! Q8_0, NEON Q8_0) dequantize each 32-element weight block
//! into registers and accumulate into vector registers over
//! column chunks, so no row-sized F32 expansion is ever
//! needed; they may differ from the oracle within the M3
//! tolerance (max abs diff ≤ 1e-4 relative to the result's
//! magnitude). Q4_0 stays scalar in M4.
//!
//! Dispatch mirrors [`crate::gemv::quantized_gemv`]: the
//! public function detects the usable feature set once per
//! process, and [`quantized_gemm_with_features`] takes an
//! explicit [`FeatureSet`] — the testable seam. Passing
//! [`FeatureSet::empty`] forces the scalar path.
//!
//! M5 Slice 3 adds register-tiled kernels: AVX2 4 rows x 16
//! columns and AVX-512 4 rows x 32 columns, loop order rows
//! -> columns -> k-blocks, one dequantized weight block
//! serving 16/32 columns and one X load serving 4 rows.
//! The tiled kernels take tileable shapes (`rows % 4 == 0`,
//! `n % 16 == 0` AVX2 / `n % 32 == 0` AVX-512); other
//! shapes fall back to the M4 kernel, which handles any
//! shape. No packing: for the model shapes X (up to 11 MB)
//! fits in this machine's 32 MB L3, and the row-block loop
//! order keeps each row-block's weights L1-resident across
//! column chunks, so the only traffic that grows with n is
//! X, re-read from L3 rather than RAM.
//!
//! F16/F32 weights are rejected with
//! [`QuantError::UnsupportedDtype`]: the F32 GEMM already
//! exists in `rci-kernels`, and this module is the quantized
//! path only.

use std::sync::OnceLock;

use half::f16;
use rci_kernels::FeatureSet;
use rci_tensor::DType;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, __m256i, __m512, _mm_loadu_si128, _mm_srli_si128, _mm256_add_ps, _mm256_cvtepi8_epi32,
    _mm256_cvtepi32_ps, _mm256_extracti128_si256, _mm256_fmadd_ps, _mm256_loadu_ps,
    _mm256_loadu_si256, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    _mm512_add_ps, _mm512_cvtepi8_epi32, _mm512_cvtepi32_ps, _mm512_fmadd_ps, _mm512_loadu_ps,
    _mm512_mul_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps,
};

use crate::decode::{BLOCK_ELEMENTS, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES};
use crate::descriptor::{ValueEncoding, descriptor, descriptor_or_error};
use crate::error::QuantError;

/// Arguments of [`quantized_gemm`], grouped so the call does
/// not need ten positional arguments (the registry's
/// `GemmCall` does the same for the F32 GEMM).
pub struct QuantGemmArgs<'a> {
    /// Quantized weight dtype: Q8_0 or Q4_0.
    pub dtype: DType,
    /// Weight bytes: `rows` rows of `cols` elements each,
    /// row-major, in `dtype` layout.
    pub weight: &'a [u8],
    /// Output rows (weight rows).
    pub rows: usize,
    /// Weight columns (must be a multiple of 32 for
    /// quantized dtypes).
    pub cols: usize,
    /// Right-hand matrix: `cols x n`, row-major F32.
    pub x: &'a [f32],
    /// Output columns.
    pub n: usize,
    /// Output: `rows x n`, row-major F32, updated in place.
    pub y: &'a mut [f32],
    /// Scale of the product term.
    pub alpha: f32,
    /// Scale of the existing `y` term.
    pub beta: f32,
    /// Caller scratch: at least `cols` F32, used by the
    /// scalar path to hold one dequantized weight row.
    /// SIMD paths validate it but do not write it.
    pub scratch: &'a mut [f32],
}

/// The feature set usable on this machine, detected once per
/// process (same caching rationale as `gemv`).
fn detected_features() -> &'static FeatureSet {
    static FEATURES: OnceLock<FeatureSet> = OnceLock::new();
    FEATURES.get_or_init(FeatureSet::detect)
}

/// Whether the AVX2 Q8_0 GEMM kernel is the dispatched
/// backend for `features`: x86-64 only, and only when
/// `avx2` and `fma` are both usable. The function itself is
/// x86-64-only (its only call site is cfg-gated the same
/// way); on other targets the dispatch goes straight to the
/// scalar path.
#[cfg(target_arch = "x86_64")]
fn avx2_q8_0_selected(features: &FeatureSet) -> bool {
    cfg!(target_arch = "x86_64") && features.has("avx2") && features.has("fma")
}

/// Whether the AVX-512 Q8_0 tiled GEMM kernel is the
/// dispatched backend for `features` (M5 Slice 3): x86-64
/// only, and only when `avx512f` and `fma` are both usable.
/// Only AVX-512F is required — the kernel uses 512-bit
/// loads, FMA and widening, none of which need BW or VL.
#[cfg(target_arch = "x86_64")]
fn avx512_q8_0_selected(features: &FeatureSet) -> bool {
    cfg!(target_arch = "x86_64") && features.has("avx512f") && features.has("fma")
}

/// Whether the NEON Q8_0 GEMM kernel is the dispatched
/// backend for `features`: AArch64 only, and only when
/// `neon` is usable.
#[cfg(target_arch = "aarch64")]
fn neon_q8_0_selected(features: &FeatureSet) -> bool {
    cfg!(target_arch = "aarch64") && features.has("neon")
}

/// Validate the arguments of [`quantized_gemm`] and return
/// the encoded byte count of one weight row.
///
/// Checks, in order: dtype (Q8_0/Q4_0 only), `cols` a
/// multiple of 32, weight length, `x` length (`cols * n`),
/// `y` length (`rows * n`), scratch length (`>= cols`).
/// Length products use checked arithmetic and report a
/// [`QuantError::LengthMismatch`] with the saturated value
/// instead of panicking.
fn validate(args: &QuantGemmArgs<'_>) -> Result<usize, QuantError> {
    let desc = descriptor_or_error(args.dtype, "quantized_gemm")?;
    if !desc.is_quantized() {
        return Err(QuantError::UnsupportedDtype {
            dtype: args.dtype,
            operation: "quantized_gemm",
        });
    }
    if !args.cols.is_multiple_of(BLOCK_ELEMENTS) {
        return Err(QuantError::ColsNotMultipleOfBlock {
            dtype: args.dtype,
            cols: args.cols,
        });
    }
    let blocks = args.cols / BLOCK_ELEMENTS;
    let row_bytes = blocks.saturating_mul(desc.block_bytes);
    let expected_weight = args.rows.saturating_mul(row_bytes);
    if args.weight.len() != expected_weight {
        return Err(QuantError::LengthMismatch {
            dtype: args.dtype,
            what: "weight data",
            expected: expected_weight,
            got: args.weight.len(),
        });
    }
    let expected_x = args.cols.saturating_mul(args.n);
    if args.x.len() != expected_x {
        return Err(QuantError::LengthMismatch {
            dtype: args.dtype,
            what: "input matrix",
            expected: expected_x,
            got: args.x.len(),
        });
    }
    let expected_y = args.rows.saturating_mul(args.n);
    if args.y.len() != expected_y {
        return Err(QuantError::LengthMismatch {
            dtype: args.dtype,
            what: "output matrix",
            expected: expected_y,
            got: args.y.len(),
        });
    }
    if args.scratch.len() < args.cols {
        return Err(QuantError::LengthMismatch {
            dtype: args.dtype,
            what: "scratch",
            expected: args.cols,
            got: args.scratch.len(),
        });
    }
    Ok(row_bytes)
}

/// Read the F16 scale at the head of a quantized block.
fn block_scale(block: &[u8]) -> f32 {
    f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32()
}

/// Dequantize one weight row into `out` (exactly `cols`
/// elements), for the scalar path. The caller validated
/// lengths.
fn dequantize_row(dtype: DType, row: &[u8], out: &mut [f32]) {
    let desc = descriptor(dtype).expect("validated dtype has a descriptor");
    match desc.encoding {
        ValueEncoding::Q8 => {
            for (out_block, block) in out
                .chunks_mut(BLOCK_ELEMENTS)
                .zip(row.as_chunks::<Q8_0_BLOCK_BYTES>().0)
            {
                let scale = block_scale(block);
                for (dst, &q) in out_block.iter_mut().zip(&block[2..]) {
                    *dst = scale * f32::from(q as i8);
                }
            }
        }
        ValueEncoding::Q4 { bias } => {
            for (out_block, block) in out
                .chunks_mut(BLOCK_ELEMENTS)
                .zip(row.as_chunks::<Q4_0_BLOCK_BYTES>().0)
            {
                let scale = block_scale(block);
                for (pair, &byte) in out_block.chunks_mut(2).zip(&block[2..]) {
                    pair[0] = scale * (f32::from(byte & 0x0f) + f32::from(bias));
                    pair[1] = scale * (f32::from(byte >> 4) + f32::from(bias));
                }
            }
        }
        ValueEncoding::Plain => unreachable!("validated dtype is quantized"),
    }
}

/// Scalar quantized GEMM: literal decode-then-GEMM.
/// For each output element, the dot of the dequantized
/// weight row with the `X` column, accumulated sequentially
/// in F32, then `alpha * acc + beta * y_old`.
fn gemm_scalar(args: &mut QuantGemmArgs<'_>, row_bytes: usize) {
    let (rows, cols, n) = (args.rows, args.cols, args.n);
    let (alpha, beta) = (args.alpha, args.beta);
    for j in 0..rows {
        let row = &args.weight[j * row_bytes..(j + 1) * row_bytes];
        dequantize_row(args.dtype, row, &mut args.scratch[..cols]);
        for c in 0..n {
            let mut acc = 0.0_f32;
            for k in 0..cols {
                acc += args.scratch[k] * args.x[k * n + c];
            }
            let y = &mut args.y[j * n + c];
            *y = alpha * acc + beta * *y;
        }
    }
}

/// `C = alpha * (W_q x X) + beta * C` with a quantized
/// weight matrix. See the module docs for the contract and
/// dispatch. `scratch` must hold at least `cols` F32 (the
/// scalar path dequantizes one weight row into it).
pub fn quantized_gemm(args: &mut QuantGemmArgs<'_>) -> Result<(), QuantError> {
    quantized_gemm_with_features(args, detected_features())
}

/// [`quantized_gemm`] with an explicit feature set: the
/// testable dispatch seam. Passing [`FeatureSet::empty`]
/// forces the scalar path.
pub fn quantized_gemm_with_features(
    args: &mut QuantGemmArgs<'_>,
    features: &FeatureSet,
) -> Result<(), QuantError> {
    let row_bytes = validate(args)?;
    #[cfg(target_arch = "aarch64")]
    if args.dtype == DType::Q8_0 && neon_q8_0_selected(features) {
        crate::neon::gemm_q8_0_neon(args, row_bytes);
        return Ok(());
    }
    // See `dot.rs`: the x86-64 branches are cfg-gated
    // because the functions only exist on x86-64. The
    // tiled kernels take tileable shapes first (M5 Slice 3);
    // each wrapper falls back internally — AVX-512 to AVX2
    // tiled, AVX2 tiled to the M4 kernel, either to scalar
    // when its features are not usable — so any shape and
    // any feature set reaches a correct result here.
    #[cfg(target_arch = "x86_64")]
    if args.dtype == DType::Q8_0 {
        if avx512_q8_0_selected(features) {
            gemm_q8_0_avx512(args, row_bytes);
            return Ok(());
        }
        if avx2_q8_0_selected(features) {
            gemm_q8_0_avx2_tiled(args, row_bytes);
            return Ok(());
        }
    }
    gemm_scalar(args, row_bytes);
    Ok(())
}

// ---------------------------------------------------------------------
// AVX2 Q8_0 GEMM (x86-64 only)
// ---------------------------------------------------------------------

/// Whether AVX2 and FMA are usable on this CPU right now
/// (x86-64 only). The second gate, mirroring the GEMV/dot
/// kernels.
#[cfg(target_arch = "x86_64")]
fn avx2_fma_usable() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// AVX2 Q8_0 GEMM (x86-64 only). Same contract as
/// [`quantized_gemm`]: when AVX2/FMA are not usable, or the
/// dtype is not Q8_0, this runs the scalar path, so it is
/// safe to call unconditionally on x86-64.
#[cfg(target_arch = "x86_64")]
pub fn gemm_q8_0_avx2(args: &mut QuantGemmArgs<'_>, row_bytes: usize) {
    if avx2_fma_usable() {
        // SAFETY (call of a `#[target_feature]` function):
        // the arguments were validated by the caller (see
        // `validate`), all loads inside are unaligned, and
        // AVX2/FMA were just confirmed with
        // `is_x86_feature_detected!`.
        unsafe { gemm_q8_0_avx2_inner(args, row_bytes) }
    } else {
        gemm_scalar(args, row_bytes);
    }
}

/// Dequantize one 32-element Q8_0 block into four 8-lane
/// F32 vectors (already scaled), using the same widening as
/// the GEMV kernel.
///
/// # Safety
///
/// `block` must point at a full 34-byte Q8_0 block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dequant_block_q8_0_avx2(block: *const u8) -> [std::arch::x86_64::__m256; 4] {
    unsafe {
        let scale = f16::from_bits(u16::from_le_bytes([*block, *block.add(1)])).to_f32();
        let scale_v = _mm256_set1_ps(scale);
        let q = _mm256_loadu_si256(block.add(2) as *const __m256i);
        let lo = _mm256_extracti128_si256::<0>(q);
        let hi = _mm256_extracti128_si256::<1>(q);
        [
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), scale_v),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo))),
                scale_v,
            ),
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), scale_v),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi))),
                scale_v,
            ),
        ]
    }
}

/// # Safety
///
/// The caller must have confirmed that `avx2` and `fma`
/// are usable on this CPU, and `args` must have passed
/// [`validate`] (with `row_bytes` its return value).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_q8_0_avx2_inner(args: &mut QuantGemmArgs<'_>, row_bytes: usize) {
    // SAFETY (AVX2 per-row, per-block dequantize + FMA
    // GEMM): the arguments were validated (weight holds
    // exactly `rows * row_bytes` bytes, `x` exactly
    // `cols * n`, `y` exactly `rows * n`, `cols` a multiple
    // of 32); every block slice is in bounds; all loads are
    // unaligned; `weight`/`x` are only read; `y` is written
    // once per output element after its accumulation is
    // complete; AVX2/FMA were confirmed by the caller.
    // `w_buf` is a stack array of exactly 32 F32.
    unsafe {
        let (rows, cols, n) = (args.rows, args.cols, args.n);
        let (alpha, beta) = (args.alpha, args.beta);
        let blocks = cols / BLOCK_ELEMENTS;
        let mut w_buf = [0.0_f32; BLOCK_ELEMENTS];
        for j in 0..rows {
            let row_ptr = args.weight.as_ptr().add(j * row_bytes);
            // Full 8-wide column chunks, accumulated in a
            // register; the tail (n % 8 columns) is scalar.
            let mut c = 0;
            while c + 8 <= n {
                let mut acc = _mm256_setzero_ps();
                for b in 0..blocks {
                    let block = row_ptr.add(b * Q8_0_BLOCK_BYTES);
                    let w = dequant_block_q8_0_avx2(block);
                    _mm256_storeu_ps(w_buf.as_mut_ptr(), w[0]);
                    _mm256_storeu_ps(w_buf.as_mut_ptr().add(8), w[1]);
                    _mm256_storeu_ps(w_buf.as_mut_ptr().add(16), w[2]);
                    _mm256_storeu_ps(w_buf.as_mut_ptr().add(24), w[3]);
                    for (k, &w) in w_buf.iter().enumerate() {
                        let wv = _mm256_set1_ps(w);
                        let xv =
                            _mm256_loadu_ps(args.x.as_ptr().add((b * BLOCK_ELEMENTS + k) * n + c));
                        acc = _mm256_fmadd_ps(wv, xv, acc);
                    }
                }
                let y_ptr = args.y.as_mut_ptr().add(j * n + c);
                let y_old = _mm256_loadu_ps(y_ptr);
                let alpha_v = _mm256_set1_ps(alpha);
                let beta_v = _mm256_set1_ps(beta);
                let out = _mm256_add_ps(_mm256_mul_ps(acc, alpha_v), _mm256_mul_ps(y_old, beta_v));
                _mm256_storeu_ps(y_ptr, out);
                c += 8;
            }
            // Scalar tail for the remaining columns.
            for c in c..n {
                let mut acc = 0.0_f32;
                for b in 0..blocks {
                    let block = row_ptr.add(b * Q8_0_BLOCK_BYTES);
                    let w = dequant_block_q8_0_avx2(block);
                    _mm256_storeu_ps(w_buf.as_mut_ptr(), w[0]);
                    _mm256_storeu_ps(w_buf.as_mut_ptr().add(8), w[1]);
                    _mm256_storeu_ps(w_buf.as_mut_ptr().add(16), w[2]);
                    _mm256_storeu_ps(w_buf.as_mut_ptr().add(24), w[3]);
                    for (k, &w) in w_buf.iter().enumerate() {
                        acc += w * *args.x.as_ptr().add((b * BLOCK_ELEMENTS + k) * n + c);
                    }
                }
                let y = args.y.as_mut_ptr().add(j * n + c);
                *y = alpha * acc + beta * *y;
            }
        }
    }
}

// ---------------------------------------------------------------------
// AVX2 Q8_0 tiled GEMM (x86-64 only, M5 Slice 3)
// ---------------------------------------------------------------------

/// Whether AVX-512F and FMA are usable on this CPU right now
/// (x86-64 only), mirroring [`avx2_fma_usable`].
#[cfg(target_arch = "x86_64")]
fn avx512_fma_usable() -> bool {
    std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("fma")
}

/// AVX2 Q8_0 tiled GEMM (x86-64 only). Same contract as
/// [`quantized_gemm`]: when AVX2/FMA are not usable this
/// runs the scalar path, and when the shape is not tileable
/// (`rows % 4 != 0` or `n % 16 != 0`) it runs the M4 AVX2
/// kernel, so it is safe to call unconditionally on x86-64.
///
/// A tile is 4 rows x 16 columns (8 accumulators); the
/// loop order is rows -> columns -> k-blocks, so each X
/// load serves 4 rows and each dequantized weight serves
/// 16 columns, and each row-block's weights stay
/// L1-resident across column chunks. Per k element: 2 X
/// loads, 4 broadcasts, 8 FMAs.
#[cfg(target_arch = "x86_64")]
pub fn gemm_q8_0_avx2_tiled(args: &mut QuantGemmArgs<'_>, row_bytes: usize) {
    if !avx2_fma_usable() {
        gemm_scalar(args, row_bytes);
    } else if args.rows.is_multiple_of(4) && args.n.is_multiple_of(16) {
        // SAFETY (call of a `#[target_feature]` function):
        // the arguments were validated by the caller (see
        // `validate`), all loads inside are unaligned, the
        // shape is tileable by the check above, and AVX2/FMA
        // were just confirmed with `is_x86_feature_detected!`.
        unsafe { gemm_q8_0_avx2_tiled_inner(args, row_bytes) }
    } else {
        gemm_q8_0_avx2(args, row_bytes);
    }
}

/// # Safety
///
/// The caller must have confirmed that `avx2` and `fma`
/// are usable on this CPU, and `args` must have passed
/// [`validate`] (with `row_bytes` its return value) with
/// `args.rows % 4 == 0` and `args.n % 16 == 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// The FMA loop below indexes `w_buf[r][k]` and
// `acc[r]` in lockstep on purpose: the two X loads
// per k are shared across the 4 rows. The iterator
// form would either load X four times (once per
// row) or need a transposed weight buffer, so the
// range loop stays.
#[allow(clippy::needless_range_loop)]
unsafe fn gemm_q8_0_avx2_tiled_inner(args: &mut QuantGemmArgs<'_>, row_bytes: usize) {
    // SAFETY (AVX2 tiled dequantize + FMA GEMM): the
    // arguments were validated (weight holds exactly
    // `rows * row_bytes` bytes, `x` exactly `cols * n`,
    // `y` exactly `rows * n`, `cols` a multiple of 32);
    // `rows` and `n` are tileable by the caller's
    // precondition, so every `j0 + r` and `c0 + 8` index is
    // in bounds; every block slice is in bounds; all loads
    // are unaligned; `weight`/`x` are only read; each `y`
    // element is written once, after its accumulation over
    // all k-blocks is complete; AVX2/FMA were confirmed by
    // the caller. `w_buf` is a stack array of 4 x 32 F32.
    unsafe {
        let (rows, cols, n) = (args.rows, args.cols, args.n);
        let (alpha, beta) = (args.alpha, args.beta);
        let blocks = cols / BLOCK_ELEMENTS;
        let mut w_buf = [[0.0_f32; BLOCK_ELEMENTS]; 4];
        for j0 in (0..rows).step_by(4) {
            for c0 in (0..n).step_by(16) {
                let mut acc = [[_mm256_setzero_ps(); 2]; 4];
                for b in 0..blocks {
                    for (r, w_row) in w_buf.iter_mut().enumerate() {
                        let block = args
                            .weight
                            .as_ptr()
                            .add((j0 + r) * row_bytes + b * Q8_0_BLOCK_BYTES);
                        let w = dequant_block_q8_0_avx2(block);
                        _mm256_storeu_ps(w_row.as_mut_ptr(), w[0]);
                        _mm256_storeu_ps(w_row.as_mut_ptr().add(8), w[1]);
                        _mm256_storeu_ps(w_row.as_mut_ptr().add(16), w[2]);
                        _mm256_storeu_ps(w_row.as_mut_ptr().add(24), w[3]);
                    }
                    for k in 0..BLOCK_ELEMENTS {
                        let x0 =
                            _mm256_loadu_ps(args.x.as_ptr().add((b * BLOCK_ELEMENTS + k) * n + c0));
                        let x1 = _mm256_loadu_ps(
                            args.x.as_ptr().add((b * BLOCK_ELEMENTS + k) * n + c0 + 8),
                        );
                        for r in 0..4 {
                            let wv = _mm256_set1_ps(w_buf[r][k]);
                            acc[r][0] = _mm256_fmadd_ps(wv, x0, acc[r][0]);
                            acc[r][1] = _mm256_fmadd_ps(wv, x1, acc[r][1]);
                        }
                    }
                }
                for (r, acc_row) in acc.iter().enumerate() {
                    let y_ptr = args.y.as_mut_ptr().add((j0 + r) * n + c0);
                    let alpha_v = _mm256_set1_ps(alpha);
                    let beta_v = _mm256_set1_ps(beta);
                    for (half, &acc_half) in acc_row.iter().enumerate() {
                        let y_old = _mm256_loadu_ps(y_ptr.add(half * 8));
                        let out = _mm256_add_ps(
                            _mm256_mul_ps(acc_half, alpha_v),
                            _mm256_mul_ps(y_old, beta_v),
                        );
                        _mm256_storeu_ps(y_ptr.add(half * 8), out);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------
// AVX-512 Q8_0 tiled GEMM (x86-64 only, M5 Slice 3)
// ---------------------------------------------------------------------

/// Dequantize one 32-element Q8_0 block into two 16-lane
/// F32 vectors (already scaled).
///
/// # Safety
///
/// `block` must point at a full 34-byte Q8_0 block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn dequant_block_q8_0_avx512(block: *const u8) -> [__m512; 2] {
    unsafe {
        let scale = f16::from_bits(u16::from_le_bytes([*block, *block.add(1)])).to_f32();
        let scale_v = _mm512_set1_ps(scale);
        let lo = _mm_loadu_si128(block.add(2) as *const __m128i);
        let hi = _mm_loadu_si128(block.add(18) as *const __m128i);
        [
            _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), scale_v),
            _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), scale_v),
        ]
    }
}

/// AVX-512 Q8_0 tiled GEMM (x86-64 only). Same contract as
/// [`quantized_gemm`]: when AVX-512F/FMA are not usable
/// this runs the scalar path, and when the shape is not
/// tileable (`rows % 4 != 0` or `n % 32 != 0`) it runs the
/// AVX2 tiled kernel (which itself falls back to the M4
/// kernel and then scalar), so it is safe to call
/// unconditionally on x86-64.
///
/// A tile is 4 rows x 32 columns (8 accumulators); the loop
/// order and the reuse are the AVX2 tiled kernel's, doubled
/// in width. Per k element: 2 X loads, 4 broadcasts, 8
/// 16-wide FMAs (256 FLOPs).
#[cfg(target_arch = "x86_64")]
pub fn gemm_q8_0_avx512(args: &mut QuantGemmArgs<'_>, row_bytes: usize) {
    if !avx512_fma_usable() {
        gemm_scalar(args, row_bytes);
    } else if args.rows.is_multiple_of(4) && args.n.is_multiple_of(32) {
        // SAFETY (call of a `#[target_feature]` function):
        // the arguments were validated by the caller (see
        // `validate`), all loads inside are unaligned, the
        // shape is tileable by the check above, and
        // AVX-512F/FMA were just confirmed with
        // `is_x86_feature_detected!`.
        unsafe { gemm_q8_0_avx512_tiled_inner(args, row_bytes) }
    } else {
        gemm_q8_0_avx2_tiled(args, row_bytes);
    }
}

/// # Safety
///
/// The caller must have confirmed that `avx512f` and `fma`
/// are usable on this CPU, and `args` must have passed
/// [`validate`] (with `row_bytes` its return value) with
/// `args.rows % 4 == 0` and `args.n % 32 == 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
// The FMA loop below indexes `w_buf[r][k]` and
// `acc[r]` in lockstep on purpose: the two X loads
// per k are shared across the 4 rows. The iterator
// form would either load X four times (once per
// row) or need a transposed weight buffer, so the
// range loop stays.
#[allow(clippy::needless_range_loop)]
unsafe fn gemm_q8_0_avx512_tiled_inner(args: &mut QuantGemmArgs<'_>, row_bytes: usize) {
    // SAFETY (AVX-512 tiled dequantize + FMA GEMM): the
    // arguments were validated (weight holds exactly
    // `rows * row_bytes` bytes, `x` exactly `cols * n`,
    // `y` exactly `rows * n`, `cols` a multiple of 32);
    // `rows` and `n` are tileable by the caller's
    // precondition, so every `j0 + r` and `c0 + 16` index
    // is in bounds; every block slice is in bounds; all
    // loads are unaligned; `weight`/`x` are only read;
    // each `y` element is written once, after its
    // accumulation over all k-blocks is complete;
    // AVX-512F/FMA were confirmed by the caller. `w_buf`
    // is a stack array of 4 x 32 F32.
    unsafe {
        let (rows, cols, n) = (args.rows, args.cols, args.n);
        let (alpha, beta) = (args.alpha, args.beta);
        let blocks = cols / BLOCK_ELEMENTS;
        let mut w_buf = [[0.0_f32; BLOCK_ELEMENTS]; 4];
        for j0 in (0..rows).step_by(4) {
            for c0 in (0..n).step_by(32) {
                let mut acc = [[_mm512_setzero_ps(); 2]; 4];
                for b in 0..blocks {
                    for (r, w_row) in w_buf.iter_mut().enumerate() {
                        let block = args
                            .weight
                            .as_ptr()
                            .add((j0 + r) * row_bytes + b * Q8_0_BLOCK_BYTES);
                        let w = dequant_block_q8_0_avx512(block);
                        _mm512_storeu_ps(w_row.as_mut_ptr(), w[0]);
                        _mm512_storeu_ps(w_row.as_mut_ptr().add(16), w[1]);
                    }
                    for k in 0..BLOCK_ELEMENTS {
                        let x0 =
                            _mm512_loadu_ps(args.x.as_ptr().add((b * BLOCK_ELEMENTS + k) * n + c0));
                        let x1 = _mm512_loadu_ps(
                            args.x.as_ptr().add((b * BLOCK_ELEMENTS + k) * n + c0 + 16),
                        );
                        for r in 0..4 {
                            let wv = _mm512_set1_ps(w_buf[r][k]);
                            acc[r][0] = _mm512_fmadd_ps(wv, x0, acc[r][0]);
                            acc[r][1] = _mm512_fmadd_ps(wv, x1, acc[r][1]);
                        }
                    }
                }
                for (r, acc_row) in acc.iter().enumerate() {
                    let y_ptr = args.y.as_mut_ptr().add((j0 + r) * n + c0);
                    let alpha_v = _mm512_set1_ps(alpha);
                    let beta_v = _mm512_set1_ps(beta);
                    for (half, &acc_half) in acc_row.iter().enumerate() {
                        let y_old = _mm512_loadu_ps(y_ptr.add(half * 16));
                        let out = _mm512_add_ps(
                            _mm512_mul_ps(acc_half, alpha_v),
                            _mm512_mul_ps(y_old, beta_v),
                        );
                        _mm512_storeu_ps(y_ptr.add(half * 16), out);
                    }
                }
            }
        }
    }
}
